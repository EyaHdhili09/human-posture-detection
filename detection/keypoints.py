"""Définitions des 17 points clés COCO utilisés par YOLOv8 Pose.

Ce fichier est la référence commune entre la Partie A (détection) et la
Partie B (analyse des postures) : les noms ci-dessous sont exactement les
clés des dictionnaires renvoyés par ``detect_pose``.
"""

# Ordre officiel COCO (index 0 à 16) — c'est l'ordre de sortie de YOLOv8 Pose.
KEYPOINT_NAMES = [
    "nose",            # 0  nez
    "left_eye",        # 1  œil gauche
    "right_eye",       # 2  œil droit
    "left_ear",        # 3  oreille gauche
    "right_ear",       # 4  oreille droite
    "left_shoulder",   # 5  épaule gauche
    "right_shoulder",  # 6  épaule droite
    "left_elbow",      # 7  coude gauche
    "right_elbow",     # 8  coude droit
    "left_wrist",      # 9  poignet gauche
    "right_wrist",     # 10 poignet droit
    "left_hip",        # 11 hanche gauche
    "right_hip",       # 12 hanche droite
    "left_knee",       # 13 genou gauche
    "right_knee",      # 14 genou droit
    "left_ankle",      # 15 cheville gauche
    "right_ankle",     # 16 cheville droite
]

KEYPOINT_INDEX = {name: i for i, name in enumerate(KEYPOINT_NAMES)}

# Noms français (pour l'affichage dans l'interface / le rapport).
KEYPOINT_NAMES_FR = {
    "nose": "Nez", "left_eye": "Œil gauche", "right_eye": "Œil droit",
    "left_ear": "Oreille gauche", "right_ear": "Oreille droite",
    "left_shoulder": "Épaule gauche", "right_shoulder": "Épaule droite",
    "left_elbow": "Coude gauche", "right_elbow": "Coude droit",
    "left_wrist": "Poignet gauche", "right_wrist": "Poignet droit",
    "left_hip": "Hanche gauche", "right_hip": "Hanche droite",
    "left_knee": "Genou gauche", "right_knee": "Genou droit",
    "left_ankle": "Cheville gauche", "right_ankle": "Cheville droite",
}

# Segments du squelette (paires de points clés reliés) avec leur groupe,
# utilisé pour la couleur lors de la visualisation.
SKELETON = [
    # tête
    ("nose", "left_eye", "head"), ("nose", "right_eye", "head"),
    ("left_eye", "left_ear", "head"), ("right_eye", "right_ear", "head"),
    # tronc
    ("left_shoulder", "right_shoulder", "torso"),
    ("left_shoulder", "left_hip", "torso"), ("right_shoulder", "right_hip", "torso"),
    ("left_hip", "right_hip", "torso"),
    # bras
    ("left_shoulder", "left_elbow", "left_arm"), ("left_elbow", "left_wrist", "left_arm"),
    ("right_shoulder", "right_elbow", "right_arm"), ("right_elbow", "right_wrist", "right_arm"),
    # jambes
    ("left_hip", "left_knee", "left_leg"), ("left_knee", "left_ankle", "left_leg"),
    ("right_hip", "right_knee", "right_leg"), ("right_knee", "right_ankle", "right_leg"),
]

# Écarts-types par point clé définis par COCO pour le calcul de l'OKS
# (Object Keypoint Similarity). Les points du visage sont plus précis
# (sigma faible), les hanches les plus tolérantes.
COCO_SIGMAS = [
    0.026, 0.025, 0.025, 0.035, 0.035, 0.079, 0.079, 0.072, 0.072,
    0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089,
]
