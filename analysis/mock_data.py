"""
Données simulées (mock data) pour travailler sans attendre le modèle de Nada Bizid.

Le squelette est construit à partir d'angles (vue de profil), ce qui garantit
des coordonnées cohérentes et des angles connus à l'avance pour les tests.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

from analysis.keypoints import COCO_KEYPOINTS, Confidence, Keypoints

TRUNK, THIGH, SHIN, UPPER_ARM, FOREARM, HEAD = 120.0, 100.0, 95.0, 65.0, 60.0, 35.0

# posture -> (inclinaison du tronc vers l'avant, angle cuisse, angle tibia, angle bras)
# angles en degrés depuis la verticale ; + = vers l'avant (vers la droite de l'image)
POSTURE_PARAMS: Dict[str, Tuple[float, float, float, float]] = {
    "debout": (0.0, 0.0, 0.0, 5.0),
    "assis": (5.0, 90.0, 0.0, 30.0),
    "accroupi": (30.0, 80.0, -40.0, 60.0),
    "penché": (70.0, 0.0, 0.0, 80.0),
    "allongé": (90.0, 180.0, 180.0, 180.0),
}


def _down(origin, length, angle_deg):
    """Point situé à `length` de origin, direction 'vers le bas' tournée de angle_deg vers l'avant."""
    a = math.radians(angle_deg)
    return (origin[0] + length * math.sin(a), origin[1] + length * math.cos(a))


def _up(origin, length, angle_deg):
    a = math.radians(angle_deg)
    return (origin[0] + length * math.sin(a), origin[1] - length * math.cos(a))


def make_mock_pose(posture: str, hip: Tuple[float, float] = (300.0, 300.0)) -> Tuple[Keypoints, Confidence]:
    """Génère les 17 keypoints COCO d'une personne vue de profil."""
    if posture == "allongé":
        # personne couchée horizontalement : tout est tourné de 90°
        y = hip[1] + 120
        hip = (hip[0] - 40, y)
        sh = (hip[0] + TRUNK, y)
        knee = (hip[0] - THIGH, y)
        ankle = (knee[0] - SHIN, y)
        elbow = (sh[0] - UPPER_ARM, y + 5)
        wrist = (elbow[0] - FOREARM, y + 5)
        head = (sh[0] + HEAD, y - 5)
    else:
        lean, thigh_a, shin_a, arm_a = POSTURE_PARAMS[posture]
        sh = _up(hip, TRUNK, lean)
        knee = _down(hip, THIGH, thigh_a)
        ankle = _down(knee, SHIN, shin_a)
        elbow = _down(sh, UPPER_ARM, arm_a)
        wrist = _down(elbow, FOREARM, arm_a + 20)
        head = _up(sh, HEAD, lean)

    d = 6.0  # petit décalage gauche/droite pour que les deux côtés soient visibles
    kp: Keypoints = {
        "nose": (head[0] + 8, head[1]),
        "left_eye": (head[0] + 5, head[1] - 4),
        "right_eye": (head[0] + 5, head[1] - 4),
        "left_ear": (head[0] - 4, head[1] - 2),
        "right_ear": (head[0] - 4, head[1] - 2),
        "left_shoulder": (sh[0] - d, sh[1]),
        "right_shoulder": (sh[0] + d, sh[1]),
        "left_elbow": (elbow[0] - d, elbow[1]),
        "right_elbow": (elbow[0] + d, elbow[1]),
        "left_wrist": (wrist[0] - d, wrist[1]),
        "right_wrist": (wrist[0] + d, wrist[1]),
        "left_hip": (hip[0] - d, hip[1]),
        "right_hip": (hip[0] + d, hip[1]),
        "left_knee": (knee[0] - d, knee[1]),
        "right_knee": (knee[0] + d, knee[1]),
        "left_ankle": (ankle[0] - d, ankle[1]),
        "right_ankle": (ankle[0] + d, ankle[1]),
    }
    conf: Confidence = {name: 0.95 for name in COCO_KEYPOINTS}
    return kp, conf


def make_front_sitting_pose(hip=(300.0, 300.0)) -> Tuple[Keypoints, Confidence]:
    """Personne assise vue de FACE : les cuisses pointent vers la caméra et paraissent très courtes."""
    hx, hy = hip
    kp: Keypoints = {
        "nose": (hx, hy - 155), "left_eye": (hx - 8, hy - 162), "right_eye": (hx + 8, hy - 162),
        "left_ear": (hx - 18, hy - 158), "right_ear": (hx + 18, hy - 158),
        "left_shoulder": (hx - 45, hy - 120), "right_shoulder": (hx + 45, hy - 120),
        "left_elbow": (hx - 55, hy - 60), "right_elbow": (hx + 55, hy - 60),
        "left_wrist": (hx - 40, hy - 10), "right_wrist": (hx + 40, hy - 10),
        "left_hip": (hx - 30, hy), "right_hip": (hx + 30, hy),
        "left_knee": (hx - 35, hy + 35), "right_knee": (hx + 35, hy + 35),
        "left_ankle": (hx - 35, hy + 125), "right_ankle": (hx + 35, hy + 125),
    }
    return kp, {n: 0.9 for n in COCO_KEYPOINTS}


def mock_detect_pose(image=None, posture: str = "debout"):
    """Remplace detect_pose de Nada Bizid tant que le modèle n'est pas prêt (même signature de sortie)."""
    if posture == "assis (face)":
        return make_front_sitting_pose()
    return make_mock_pose(posture)


def blank_canvas(width: int = 600, height: int = 600) -> np.ndarray:
    return np.full((height, width, 3), 255, dtype=np.uint8)


MOCK_CHOICES = ["debout", "assis", "assis (face)", "accroupi", "penché", "allongé"]
