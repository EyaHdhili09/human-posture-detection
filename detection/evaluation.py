"""Évaluation du détecteur : OKS, AP (style COCO), PCK, temps d'inférence, robustesse.

- ``compute_oks``            : similarité OKS entre une prédiction et une vérité terrain.
- ``evaluate_dataset``       : évaluation complète sur un dossier au format YOLO-Pose
                               (images/ + labels/), implémentation indépendante.
- ``evaluate_ultralytics``   : évaluation officielle via ``model.val`` (mAP pose).
- ``benchmark_speed``        : temps d'inférence moyen / médian / FPS.
- ``robustness_test``        : stabilité des prédictions face à des perturbations.
"""

from __future__ import annotations

import statistics
import time
from pathlib import Path

import cv2
import numpy as np

from .inference import PoseDetector, load_image
from .keypoints import COCO_SIGMAS, KEYPOINT_NAMES

SIGMAS = np.array(COCO_SIGMAS)
OKS_THRESHOLDS = np.round(np.arange(0.50, 0.951, 0.05), 2)


# --------------------------------------------------------------------------- #
# OKS
# --------------------------------------------------------------------------- #
def compute_oks(pred_xy: np.ndarray, gt_xyv: np.ndarray, area: float) -> float:
    """Object Keypoint Similarity (définition COCO).

    OKS = Σ_i exp(-d_i² / (2 s² k_i²)) · [v_i > 0]  /  Σ_i [v_i > 0]
      d_i : distance entre point prédit et point réel
      s²  : aire de l'objet (échelle de la personne)
      k_i : 2·sigma_i, tolérance propre à chaque articulation
    """
    vis = gt_xyv[:, 2] > 0
    if vis.sum() == 0:
        return 0.0
    d2 = ((pred_xy[:, :2] - gt_xyv[:, :2]) ** 2).sum(axis=1)
    k2 = (2 * SIGMAS) ** 2
    e = d2 / (2 * max(area, 1e-6) * k2)          # = d² / (2 s² k²) avec s² = area
    return float(np.exp(-e)[vis].mean())


def per_keypoint_oks(pred_xy, gt_xyv, area) -> np.ndarray:
    """OKS de chaque articulation (NaN si non annotée)."""
    d2 = ((pred_xy[:, :2] - gt_xyv[:, :2]) ** 2).sum(axis=1)
    ks = np.exp(-d2 / (2 * max(area, 1e-6) * (2 * SIGMAS) ** 2))
    ks[gt_xyv[:, 2] <= 0] = np.nan
    return ks


# --------------------------------------------------------------------------- #
# Lecture des annotations au format YOLO-Pose
# --------------------------------------------------------------------------- #
def read_yolo_pose_labels(label_path: Path, img_w: int, img_h: int) -> list:
    """Renvoie une liste de dicts {bbox, kpts (17x3 pixels), area}.

    Format d'une ligne : cls cx cy w h  x1 y1 v1 ... x17 y17 v17 (normalisé 0..1).
    L'aire COCO (segmentation) n'est pas disponible dans ce format : on
    l'approxime par 0,53 × aire de la boîte, convention utilisée par Ultralytics.
    """
    persons = []
    if not label_path.exists():
        return persons
    for line in label_path.read_text().strip().splitlines():
        v = np.array(line.split(), dtype=float)
        if len(v) < 5 + 17 * 3:
            continue
        cx, cy, bw, bh = v[1] * img_w, v[2] * img_h, v[3] * img_w, v[4] * img_h
        k = v[5:5 + 51].reshape(17, 3).copy()
        k[:, 0] *= img_w
        k[:, 1] *= img_h
        persons.append({
            "bbox": (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2),
            "kpts": k,
            "area": bw * bh * 0.53,
        })
    return persons


# --------------------------------------------------------------------------- #
# AP (précision moyenne) style COCO
# --------------------------------------------------------------------------- #
def _average_precision(tp: np.ndarray, scores: np.ndarray, n_gt: int) -> float:
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    tp = tp[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-9)
    # enveloppe décroissante + interpolation 101 points (comme pycocotools)
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    rec_pts = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, rec_pts, side="left")
    q = np.array([precision[i] if i < len(precision) else 0.0 for i in idx])
    return float(q.mean())


def evaluate_dataset(detector: PoseDetector, images_dir, labels_dir, pck_alpha: float = 0.2,
                     verbose: bool = True) -> dict:
    """Évaluation indépendante sur un dossier YOLO-Pose.

    Métriques :
      AP@[.50:.95], AP50, AP75 basées sur l'OKS, rappel, OKS moyen des
      personnes appariées, OKS par articulation, PCK@alpha (point correct si
      erreur < alpha × diagonale de la boîte), temps d'inférence.
    """
    images_dir, labels_dir = Path(images_dir), Path(labels_dir)
    image_paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

    all_scores, n_gt_total = [], 0
    tp_per_t = {t: [] for t in OKS_THRESHOLDS}
    matched_oks, kp_oks, pck_hits, pck_total = [], [], np.zeros(17), np.zeros(17)
    times, per_image = [], []

    for ip in image_paths:
        img = load_image(ip)
        h, w = img.shape[:2]
        gts = [g for g in read_yolo_pose_labels(labels_dir / (ip.stem + ".txt"), w, h)
               if (g["kpts"][:, 2] > 0).sum() > 0]      # COCO ignore les personnes sans point annoté
        res = detector.predict(img)
        times.append(res.inference_ms)
        preds = res.persons
        n_gt_total += len(gts)

        # matrice OKS (prédictions x vérités terrain)
        oks = np.zeros((len(preds), len(gts)))
        for i, p in enumerate(preds):
            pxy = np.array(p.raw_keypoints)[:, :2]
            for j, g in enumerate(gts):
                oks[i, j] = compute_oks(pxy, g["kpts"], g["area"])

        order = np.argsort([-p.score for p in preds])
        all_scores.extend(preds[i].score for i in order)
        for t in OKS_THRESHOLDS:
            used = set()
            for i in order:
                best_j, best = -1, t
                for j in range(len(gts)):
                    if j not in used and oks[i, j] >= best:
                        best_j, best = j, oks[i, j]
                if best_j >= 0:
                    used.add(best_j)
                tp_per_t[t].append(1 if best_j >= 0 else 0)

        # appariement « meilleur OKS » pour les statistiques détaillées
        used_p = set()
        img_oks = []
        for j, g in enumerate(gts):
            cands = [(oks[i, j], i) for i in range(len(preds)) if i not in used_p]
            if not cands:
                continue
            best, i = max(cands)
            if best <= 0.1:
                continue
            used_p.add(i)
            matched_oks.append(best)
            img_oks.append(best)
            pxy = np.array(preds[i].raw_keypoints)[:, :2]
            kp_oks.append(per_keypoint_oks(pxy, g["kpts"], g["area"]))
            x1, y1, x2, y2 = g["bbox"]
            thr = pck_alpha * np.hypot(x2 - x1, y2 - y1)
            vis = g["kpts"][:, 2] > 0
            err = np.linalg.norm(pxy - g["kpts"][:, :2], axis=1)
            pck_hits += (err < thr) & vis
            pck_total += vis

        per_image.append({"image": ip.name, "gt": len(gts), "pred": len(preds),
                          "mean_oks": round(float(np.mean(img_oks)), 3) if img_oks else None,
                          "inference_ms": round(res.inference_ms, 1)})
        if verbose:
            print(f"  {ip.name}: {len(gts)} GT, {len(preds)} prédictions, "
                  f"OKS moyen = {per_image[-1]['mean_oks']}")

    scores = np.array(all_scores)
    aps = {float(t): _average_precision(np.array(tp_per_t[t]), scores, n_gt_total) for t in OKS_THRESHOLDS}
    kp_oks_mean = np.nanmean(np.array(kp_oks), axis=0) if kp_oks else np.full(17, np.nan)
    return {
        "num_images": len(image_paths),
        "num_gt_persons": n_gt_total,
        "num_predictions": len(all_scores),
        "AP": round(float(np.nanmean(list(aps.values()))), 4),
        "AP50": round(aps[0.5], 4),
        "AP75": round(aps[0.75], 4),
        "AP_per_threshold": {f"{k:.2f}": round(v, 4) for k, v in aps.items()},
        "recall@0.5": round(sum(tp_per_t[0.5]) / max(n_gt_total, 1), 4),
        "mean_oks_matched": round(float(np.mean(matched_oks)), 4) if matched_oks else None,
        "oks_per_keypoint": {n: (None if np.isnan(v) else round(float(v), 3))
                             for n, v in zip(KEYPOINT_NAMES, kp_oks_mean)},
        f"PCK@{pck_alpha}": round(float(pck_hits.sum() / max(pck_total.sum(), 1)), 4),
        f"PCK@{pck_alpha}_per_keypoint": {n: (round(float(h / t), 3) if t else None)
                                          for n, h, t in zip(KEYPOINT_NAMES, pck_hits, pck_total)},
        "mean_inference_ms": round(float(np.mean(times)), 2) if times else None,
        "per_image": per_image,
    }


def evaluate_ultralytics(detector: PoseDetector, data_yaml: str, imgsz: int = 640) -> dict:
    """Évaluation officielle Ultralytics (mAP boîtes et mAP pose basé OKS)."""
    m = detector.model.val(data=data_yaml, imgsz=imgsz, device=detector.config.device,
                           verbose=False, plots=False)
    return {
        "box_mAP50": round(float(m.box.map50), 4),
        "box_mAP50_95": round(float(m.box.map), 4),
        "pose_mAP50": round(float(m.pose.map50), 4),
        "pose_mAP50_95": round(float(m.pose.map), 4),
        "speed_ms": {k: round(v, 2) for k, v in m.speed.items()},
    }


# --------------------------------------------------------------------------- #
# Vitesse
# --------------------------------------------------------------------------- #
def benchmark_speed(detector: PoseDetector, image, runs: int = 30, warmup: int = 5) -> dict:
    """Mesure le temps d'inférence du réseau et le temps total par image."""
    img = load_image(image)
    for _ in range(warmup):
        detector.predict(img)
    inf, tot = [], []
    for _ in range(runs):
        r = detector.predict(img)
        inf.append(r.inference_ms)
        tot.append(r.total_ms)
    return {
        "variant": detector.config.variant,
        "imgsz": detector.config.imgsz,
        "device": str(detector.model.device),
        "runs": runs,
        "inference_ms_mean": round(statistics.mean(inf), 2),
        "inference_ms_median": round(statistics.median(inf), 2),
        "inference_ms_std": round(statistics.pstdev(inf), 2),
        "total_ms_mean": round(statistics.mean(tot), 2),
        "fps": round(1000 / statistics.mean(tot), 1),
    }


# --------------------------------------------------------------------------- #
# Robustesse
# --------------------------------------------------------------------------- #
def _perturbations(img: np.ndarray) -> dict:
    h, w = img.shape[:2]
    out = {
        "sombre (x0.4)": cv2.convertScaleAbs(img, alpha=0.4, beta=0),
        "surexposée (+80)": cv2.convertScaleAbs(img, alpha=1.0, beta=80),
        "flou gaussien 15px": cv2.GaussianBlur(img, (15, 15), 0),
        "bruit gaussien σ=25": np.clip(img.astype(np.int16) + np.random.default_rng(0)
                                       .normal(0, 25, img.shape).astype(np.int16), 0, 255).astype(np.uint8),
        "basse résolution (1/4)": cv2.resize(cv2.resize(img, (w // 4, h // 4)), (w, h)),
        "niveaux de gris": cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR),
        "miroir horizontal": cv2.flip(img, 1),
    }
    return out


def robustness_test(detector: PoseDetector, image) -> list:
    """Compare les prédictions sur l'image d'origine et sur des versions dégradées.

    La prédiction sur l'image d'origine sert de référence : on mesure le
    nombre de personnes retrouvées, le nombre de points fiables et l'OKS
    moyen par rapport à la référence (le miroir est retourné et les côtés
    gauche/droite inversés avant comparaison).
    """
    img = load_image(image)
    ref = detector.predict(img)
    rows = [{"condition": "originale", "persons": len(ref.persons),
             "visible_kpts": sum(p.visible_count for p in ref.persons), "oks_vs_ref": 1.0}]
    w = img.shape[1]
    flip_idx = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
    for name, im in _perturbations(img).items():
        res = detector.predict(im)
        oks_list = []
        for rp in ref.persons:
            if rp.visible_count == 0:
                continue
            gt = np.array(rp.raw_keypoints)
            gt[:, 2] = (gt[:, 2] >= detector.config.kpt_conf).astype(float)
            x1, y1, x2, y2 = rp.bbox
            area = (x2 - x1) * (y2 - y1) * 0.53
            best = 0.0
            for pp in res.persons:
                pk = np.array(pp.raw_keypoints)
                if name.startswith("miroir"):
                    pk = pk[flip_idx]
                    pk[:, 0] = w - 1 - pk[:, 0]
                best = max(best, compute_oks(pk[:, :2], gt, area))
            oks_list.append(best)
        rows.append({"condition": name, "persons": len(res.persons),
                     "visible_kpts": sum(p.visible_count for p in res.persons),
                     "oks_vs_ref": round(float(np.mean(oks_list)), 3) if oks_list else None})
    return rows
