"""Démo en ligne de commande : détecte les poses et enregistre images annotées + JSON.

Exemples :
    python -m detection.run_demo image.jpg
    python -m detection.run_demo dossier_images/ --variant s --out results/demo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from .inference import PoseDetector, load_image
from .model import DetectorConfig
from .visualization import draw_skeleton

# .jfif = JPEG (format fréquent des images téléchargées sous Windows / WhatsApp)
EXTS = {".jpg", ".jpeg", ".jfif", ".jpe", ".png", ".bmp", ".webp", ".tif", ".tiff", ".avif", ".heic"}


def save_image(path: Path, img) -> None:
    """Écriture compatible avec les chemins contenant des accents (Windows)."""
    ok, buf = cv2.imencode(".jpg", img)
    if ok:
        buf.tofile(str(path))


def main():
    ap = argparse.ArgumentParser(description="Human Pose Estimation — YOLOv8 Pose")
    ap.add_argument("source", help="image ou dossier d'images")
    ap.add_argument("--variant", default="n", choices=list("nsmlx"))
    ap.add_argument("--conf", type=float, default=0.25, help="seuil personne")
    ap.add_argument("--kpt-conf", type=float, default=0.5, help="seuil point clé")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="results/demo")
    args = ap.parse_args()

    src = Path(args.source)
    if src.is_dir():
        files = sorted(p for p in src.iterdir() if p.is_file())
        paths = [p for p in files if p.suffix.lower() in EXTS]
        for p in files:
            if p.suffix.lower() not in EXTS:
                print(f"[ignoré] {p.name} : extension '{p.suffix}' non reconnue comme image")
    else:
        paths = [src]
    print(f"{len(paths)} image(s) à traiter")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    det = PoseDetector(DetectorConfig(variant=args.variant, conf=args.conf,
                                      kpt_conf=args.kpt_conf, device=args.device))
    for p in paths:
        try:
            img = load_image(p)
        except Exception as e:  # noqa: BLE001
            print(f"[erreur] {p.name} : impossible de lire l'image ({e})")
            continue
        res = det.predict(img)
        save_image(out / f"{p.stem}_pose.jpg", draw_skeleton(img, res.persons))
        (out / f"{p.stem}_pose.json").write_text(
            json.dumps(res.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{p.name}: {len(res.persons)} personne(s), {res.inference_ms:.1f} ms")
    print(f"Résultats dans {out.resolve()}")


if __name__ == "__main__":
    main()
