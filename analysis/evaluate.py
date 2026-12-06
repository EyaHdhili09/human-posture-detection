"""
Évaluation de la classification sur un jeu d'images réelles annotées à la main.

Organisation attendue des images (un dossier par posture réelle) :

    data/test_images/
        debout/   img1.jpg, img2.jpg, ...
        assis/    ...
        accroupi/ ...
        penché/   ...

Lancement (depuis la racine du dépôt, après intégration du module de Nada Bizid) :
    python -m analysis.evaluate --images data/test_images --out results/evaluation

Sorties :
    predictions.csv       une ligne par image (vérité, prédiction, angles)
    confusion_matrix.csv  matrice de confusion
    errors/               images mal classées annotées (pour l'analyse des erreurs)
    annotated/            toutes les images annotées
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import pandas as pd

from analysis.classification import POSTURES, classify_posture
from analysis.keypoints import normalize_detections
from analysis.visualization import draw_pose

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    parser = argparse.ArgumentParser(description="Évaluer la classification des postures.")
    parser.add_argument("--images", default="data/test_images")
    parser.add_argument("--out", default="results/evaluation")
    parser.add_argument("--min-conf", type=float, default=0.5)
    args = parser.parse_args()

    from detection.inference import detect_pose  # module de Nada Bizid

    images_dir, out = Path(args.images), Path(args.out)
    (out / "annotated").mkdir(parents=True, exist_ok=True)
    (out / "errors").mkdir(parents=True, exist_ok=True)

    rows = []
    for label_dir in sorted(p for p in images_dir.iterdir() if p.is_dir()):
        truth = label_dir.name
        for img_path in sorted(label_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXT:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            people = normalize_detections(*detect_pose(img))
            if not people:
                pred, feats, annotated = "aucune personne", {}, img
            else:
                # on évalue la personne la plus grande (boîte englobante la plus haute)
                kp, conf = max(people, key=lambda p: max(y for _, y in p[0].values()) - min(y for _, y in p[0].values()))
                res = classify_posture(kp, conf, args.min_conf)
                pred, feats = res.label, res.features
                annotated = draw_pose(img, kp, conf, feats, f"{pred} (vrai: {truth})", min_conf=args.min_conf)

            name = f"{truth}_{img_path.stem}.jpg"
            cv2.imwrite(str(out / "annotated" / name), annotated)
            if pred != truth:
                cv2.imwrite(str(out / "errors" / name), annotated)
            rows.append({"image": str(img_path), "verite": truth, "prediction": pred,
                         **{k: (round(v, 1) if v is not None else None) for k, v in feats.items()}})

    if not rows:
        print(f"Aucune image trouvée dans {images_dir}")
        return

    df = pd.DataFrame(rows)
    df.to_csv(out / "predictions.csv", index=False)
    labels = [p for p in POSTURES if p in set(df.verite) | set(df.prediction)] + \
             sorted(set(df.prediction) - set(POSTURES))
    cm = pd.crosstab(df.verite, df.prediction).reindex(index=sorted(df.verite.unique()), columns=labels, fill_value=0)
    cm.to_csv(out / "confusion_matrix.csv")

    acc = (df.verite == df.prediction).mean()
    print(f"\nImages évaluées : {len(df)}")
    print(f"Exactitude globale : {acc:.1%}\n")
    print("Matrice de confusion (lignes = vérité, colonnes = prédiction) :")
    print(cm.to_string())
    print("\nExactitude par classe :")
    print(df.assign(ok=df.verite == df.prediction).groupby("verite").ok.mean().map("{:.0%}".format).to_string())
    print(f"\nRésultats enregistrés dans {out}/")


if __name__ == "__main__":
    main()
