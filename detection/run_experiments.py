"""Lance toutes les expériences de la Partie A et enregistre les résultats dans results/.

    python -m detection.run_experiments --data datasets/coco8-pose --images data/

1. Évaluation OKS / AP / PCK (implémentation maison) sur le jeu annoté.
2. Évaluation officielle Ultralytics (si un fichier YAML de dataset est fourni).
3. Comparaison des variantes n / s (précision vs vitesse).
4. Benchmark de vitesse selon la taille d'entrée.
5. Tests de robustesse (luminosité, flou, bruit, résolution...).
6. Visualisations des squelettes sur toutes les images de test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from .evaluation import benchmark_speed, evaluate_dataset, evaluate_ultralytics, robustness_test
from .inference import PoseDetector
from .model import DetectorConfig, WEIGHTS_DIR, MODEL_VARIANTS, model_summary
from .visualization import draw_skeleton

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dossier YOLO-Pose (images/val, labels/val)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--yaml", default=None, help="YAML du dataset pour model.val (optionnel)")
    ap.add_argument("--images", nargs="*", default=[], help="images ou dossiers supplémentaires à visualiser")
    ap.add_argument("--variants", default="n,s")
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()

    out = Path(args.out)
    (out / "visualisations").mkdir(parents=True, exist_ok=True)
    data = Path(args.data)
    report = {}

    variants = [v for v in args.variants.split(",")
                if (WEIGHTS_DIR / MODEL_VARIANTS[v]["file"]).exists() or v == "n"]

    # 1-3. précision par variante
    report["variants"] = {}
    for v in variants:
        print(f"\n=== YOLOv8{v}-pose ===")
        det = PoseDetector(DetectorConfig(variant=v))
        entry = {"summary": model_summary(det.model)}
        imgs_dirs = [data / "images" / args.split]
        if args.split == "val" and (data / "images" / "train").exists():
            imgs_dirs.append(data / "images" / "train")   # coco8 : 8 images tirées de COCO train2017
        entry["evaluation"] = {}
        for d in imgs_dirs:
            entry["evaluation"][d.name] = evaluate_dataset(det, d, data / "labels" / d.name)
        if args.yaml:
            try:
                entry["ultralytics_val"] = evaluate_ultralytics(det, args.yaml)
            except Exception as e:  # noqa: BLE001
                entry["ultralytics_val"] = {"error": str(e)}
        sample = next((data / "images" / args.split).glob("*.jpg"))
        entry["speed"] = benchmark_speed(det, sample, runs=20)
        report["variants"][v] = entry

    # 4. vitesse vs taille d'entrée (modèle n)
    det = PoseDetector(DetectorConfig(variant="n"))
    sample = next((data / "images" / args.split).glob("*.jpg"))
    report["speed_vs_imgsz"] = []
    for s in (320, 480, 640, 960):
        det.config.imgsz = s
        report["speed_vs_imgsz"].append(benchmark_speed(det, sample, runs=15))
    det.config.imgsz = 640

    # 5. robustesse
    extra_paths = []
    for s in args.images:
        p = Path(s)
        extra_paths += sorted(x for x in p.iterdir() if x.suffix.lower() in {".jpg", ".png"}) if p.is_dir() else [p]
    rob_img = extra_paths[0] if extra_paths else sample
    report["robustness"] = {"image": Path(rob_img).name, "rows": robustness_test(det, rob_img)}

    # 6. visualisations
    vis_paths = extra_paths + sorted((data / "images").rglob("*.jpg"))
    report["visualisations"] = []
    for p in vis_paths:
        img = cv2.imread(str(p))
        res = det.predict(img)
        name = f"{p.stem}_pose.jpg"
        cv2.imwrite(str(out / "visualisations" / name), draw_skeleton(img, res.persons))
        (out / "visualisations" / f"{p.stem}_pose.json").write_text(
            json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        report["visualisations"].append({"image": p.name, "persons": len(res.persons),
                                         "inference_ms": round(res.inference_ms, 1)})

    (out / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nRésultats enregistrés dans {out}")


if __name__ == "__main__":
    main()
