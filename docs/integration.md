# Intégration Partie A ↔ Partie B

## Le contrat

Nada Bizid fournit dans `detection/inference.py` :

```python
def detect_pose(image):
    """
    image : tableau numpy BGR (cv2.imread / cv2.imdecode)
    return keypoints, confidence
      - une personne     : dict {nom: (x, y)}, dict {nom: score}
      - plusieurs        : list[dict], list[dict]   (recommandé)
    """
```

Les noms des articulations sont ceux de `analysis/keypoints.py::COCO_KEYPOINTS`
(`left_shoulder`, `right_knee`, ...). Coordonnées en pixels, y vers le bas.

## Exemple d'implémentation avec YOLOv8 (à valider avec Nada Bizid)

```python
# detection/inference.py
from ultralytics import YOLO
from analysis.keypoints import from_yolo_array

_model = YOLO("yolov8n-pose.pt")  # téléchargé automatiquement au premier lancement

def detect_pose(image):
    result = _model(image, verbose=False)[0]
    if result.keypoints is None or len(result.keypoints) == 0:
        return [], []
    xy = result.keypoints.xy.cpu().numpy()        # (n_personnes, 17, 2)
    conf = result.keypoints.conf
    conf = conf.cpu().numpy() if conf is not None else [None] * len(xy)
    all_kp, all_conf = [], []
    for person_xy, person_conf in zip(xy, conf):
        kp, c = from_yolo_array(person_xy, person_conf)
        all_kp.append(kp)
        all_conf.append(c)
    return all_kp, all_conf
```

Dès que ce fichier existe, l'application Streamlit le détecte automatiquement
et active le mode « Image importée ».
