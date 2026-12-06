# Human Posture Detection

Détection et analyse des postures humaines à partir d'images (Python, PyTorch, YOLOv8 Pose, OpenCV, Streamlit).

| Partie | Responsable | Dossier |
|---|---|---|
| A — Détection des points clés (YOLOv8 Pose) | Personne 1 | `detection/` |
| B — Angles, classification, interface Streamlit | Personne 2 | `analysis/`, `app/` |

## Installation

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate     Linux/Mac : source .venv/bin/activate
pip install -r requirements.txt
```

Les poids `yolov8n-pose.pt` sont dans `weights/`. Les autres tailles (`s`, `m`, `l`, `x`) sont téléchargées automatiquement au premier usage.

## Partie A — utilisation

### Contrat avec la Partie B

```python
from detection import detect_pose

keypoints, confidence = detect_pose(image)
```

- **image** : chemin, tableau OpenCV (BGR), octets, `PIL.Image`, ou directement le fichier renvoyé par `st.file_uploader`.
- **keypoints** : `{"left_shoulder": (x, y), ..., "left_ankle": None}`, avec les 17 points COCO et les coordonnées en pixels dans l'image d'origine (origine en haut à gauche, y vers le bas).
- Un point vaut **`None`** si sa confiance est inférieure à 0,5 (articulation cachée ou hors de l'image). La Partie B doit ignorer les angles qui utilisent un point `None`.
- **confidence** : `{"left_shoulder": 0.98, ...}` (entre 0 et 1).
- Si aucune personne n'est détectée, la fonction renvoie deux dictionnaires vides `{}`, `{}`.
- La liste des noms est dans `detection.KEYPOINT_NAMES`, et les noms français dans `KEYPOINT_NAMES_FR`.

Pour un exemple réel de sortie (utile comme mock data), voir `results/exemple_sortie_detect_pose.json`.

### Plusieurs personnes et visualisation

```python
from detection import detect_poses, draw_skeleton, to_rgb

result = detect_poses(image)          # PoseResult
for p in result.persons:              # triées de la plus grande à la plus petite
    print(p.person_id, p.score, p.bbox, p.keypoints)

annotated = draw_skeleton(image_bgr, result.persons)
st.image(to_rgb(annotated))           # dans Streamlit
```

Pour Streamlit, il faut créer le détecteur une seule fois :

```python
@st.cache_resource
def get_model():
    from detection import PoseDetector
    return PoseDetector(variant="n")   # ou "s", plus précis mais 3x plus lent

result = get_model().predict(uploaded_file)
```

### Scripts

```bash
python -m detection.run_demo data/test_images/            # images annotées + JSON → results/demo
python -m detection.run_experiments --data datasets/coco8-pose --yaml datasets/coco8-pose.yaml --images data/test_images
python -m detection.make_figures                           # graphiques → docs/figures
pytest tests/ -v
```

Pour `--yaml`, il faut d'abord indiquer à Ultralytics où se trouve le dossier des datasets :
`yolo settings datasets_dir=<chemin>/datasets`

## Structure

```
detection/
  keypoints.py       17 points COCO, squelette, sigmas OKS
  model.py           chargement / configuration de YOLOv8 Pose
  inference.py       detect_pose, detect_poses, PoseDetector  ← interface publique
  visualization.py   dessin des squelettes
  evaluation.py      OKS, AP, PCK, vitesse, robustesse
  run_demo.py / run_experiments.py / make_figures.py
datasets/coco8-pose  8 images COCO annotées (évaluation)
data/test_images     images de test supplémentaires
results/             metrics.json, visualisations/
docs/figures/        schéma d'architecture et graphiques
tests/               tests unitaires
```

## Évaluation complète sur COCO val2017 (optionnelle)

Nos mesures utilisent coco8-pose (8 images). Pour reproduire les chiffres officiels sur les 5 000 images de COCO val2017 :

```bash
yolo pose val model=weights/yolov8n-pose.pt data=coco-pose.yaml
```

Attention : le script de téléchargement de `coco-pose.yaml` récupère tout COCO 2017 (environ 20 Go).
