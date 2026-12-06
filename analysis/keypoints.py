"""
Structure des points clés COCO (17 keypoints) + format d'échange avec Nada Bizid.

Contrat (défini avec Nada Bizid) :
    detect_pose(image) -> (keypoints, confidence)

    - keypoints  : dict {nom_articulation: (x, y)}            -> une seule personne
                   OU list[dict]                              -> plusieurs personnes
    - confidence : dict {nom_articulation: score entre 0 et 1}
                   OU list[dict] (même longueur que keypoints)
                   OU None (toutes les confiances = 1.0)

Les coordonnées sont en pixels, origine en haut à gauche (y vers le bas),
comme dans OpenCV et YOLOv8.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

Point = Tuple[float, float]
Keypoints = Dict[str, Point]
Confidence = Dict[str, float]

# Ordre officiel des 17 keypoints COCO (c'est aussi l'ordre de sortie de YOLOv8-Pose)
COCO_KEYPOINTS: List[str] = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

# Connexions du squelette (paires de keypoints reliées par un segment)
SKELETON: List[Tuple[str, str]] = [
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
    ("nose", "left_eye"),
    ("nose", "right_eye"),
    ("left_eye", "left_ear"),
    ("right_eye", "right_ear"),
]


def from_yolo_array(xy, conf=None) -> Tuple[Keypoints, Confidence]:
    """
    Convertit la sortie brute YOLOv8 d'UNE personne (tableau 17x2 et 17 scores)
    en dictionnaires nommés. Utile si Nada Bizid renvoie des tableaux.

    Un point (0, 0) signifie "non détecté" chez YOLO -> confiance mise à 0.
    """
    keypoints: Keypoints = {}
    confidence: Confidence = {}
    for i, name in enumerate(COCO_KEYPOINTS):
        x, y = float(xy[i][0]), float(xy[i][1])
        c = float(conf[i]) if conf is not None else 1.0
        if x == 0.0 and y == 0.0:
            c = 0.0
        keypoints[name] = (x, y)
        confidence[name] = c
    return keypoints, confidence


def normalize_detections(
    keypoints: Union[Keypoints, List[Keypoints]],
    confidence: Optional[Union[Confidence, List[Confidence]]] = None,
) -> List[Tuple[Keypoints, Confidence]]:
    """
    Transforme la sortie de detect_pose en une liste [(keypoints, confidence), ...],
    une entrée par personne. Accepte une ou plusieurs personnes.
    """
    if keypoints is None:
        return []
    if isinstance(keypoints, dict):
        keypoints = [keypoints]
        confidence = [confidence] if confidence is not None else [None]
    if confidence is None:
        confidence = [None] * len(keypoints)

    people = []
    for kp, conf in zip(keypoints, confidence):
        if not kp:
            continue
        kp = {k: (float(v[0]), float(v[1])) if v is not None else None for k, v in kp.items()}
        if conf is None:
            conf = {k: 1.0 for k in kp}
        people.append((kp, dict(conf)))
    return people
