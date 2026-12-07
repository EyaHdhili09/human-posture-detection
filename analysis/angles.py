"""
Calcul des angles articulaires à partir des keypoints COCO.

Deux types de mesures :
1. Angle à une articulation B formé par trois points A-B-C
   (ex. genou = hanche-genou-cheville). 180° = membre tendu.
2. Inclinaison d'un segment par rapport à la verticale
   (ex. tronc = milieu des hanches -> milieu des épaules). 0° = vertical.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

from analysis.keypoints import Confidence, Keypoints, Point

DEFAULT_MIN_CONF = 0.5

# Articulations mesurées : nom -> (A, B, C), l'angle est calculé au point B
JOINT_TRIPLETS = {
    "left_elbow": ("left_shoulder", "left_elbow", "left_wrist"),
    "right_elbow": ("right_shoulder", "right_elbow", "right_wrist"),
    "left_shoulder": ("left_elbow", "left_shoulder", "left_hip"),
    "right_shoulder": ("right_elbow", "right_shoulder", "right_hip"),
    "left_hip": ("left_shoulder", "left_hip", "left_knee"),
    "right_hip": ("right_shoulder", "right_hip", "right_knee"),
    "left_knee": ("left_hip", "left_knee", "left_ankle"),
    "right_knee": ("right_hip", "right_knee", "right_ankle"),
}


def angle_between(a: Point, b: Point, c: Point) -> Optional[float]:
    """
    Angle ABC en degrés (0 à 180), calculé au point b.

    Formule : cos(θ) = (BA · BC) / (|BA| * |BC|)
    Renvoie None si un des deux segments a une longueur nulle.
    """
    ba = np.array(a, dtype=float) - np.array(b, dtype=float)
    bc = np.array(c, dtype=float) - np.array(b, dtype=float)
    norm = np.linalg.norm(ba) * np.linalg.norm(bc)
    if norm < 1e-9:
        return None
    cos_theta = np.clip(np.dot(ba, bc) / norm, -1.0, 1.0)  # clip : évite arccos(1.0000001)
    return float(math.degrees(math.acos(cos_theta)))


def inclination_from_vertical(start: Point, end: Point) -> Optional[float]:
    """
    Angle (0 à 90°) entre le segment start->end et la verticale.
    0° = segment vertical, 90° = segment horizontal.
    Le sens du segment n'a pas d'importance.
    """
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return None
    return float(math.degrees(math.atan2(abs(dx), abs(dy))))


def distance(a: Point, b: Point) -> float:
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


def midpoint(a: Point, b: Point) -> Point:
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


def _visible(name: str, keypoints: Keypoints, confidence: Confidence, min_conf: float) -> bool:
    return keypoints.get(name) is not None and confidence.get(name, 1.0) >= min_conf


def _mid_or_single(left: str, right: str, kp: Keypoints, conf: Confidence, min_conf: float) -> Optional[Point]:
    """Milieu des deux côtés si visibles, sinon le côté visible, sinon None."""
    l_ok = _visible(left, kp, conf, min_conf)
    r_ok = _visible(right, kp, conf, min_conf)
    if l_ok and r_ok:
        return midpoint(kp[left], kp[right])
    if l_ok:
        return kp[left]
    if r_ok:
        return kp[right]
    return None


def compute_joint_angles(
    keypoints: Keypoints,
    confidence: Optional[Confidence] = None,
    min_conf: float = DEFAULT_MIN_CONF,
) -> Dict[str, Optional[float]]:
    """
    Calcule l'angle de chaque articulation de JOINT_TRIPLETS.
    Une articulation vaut None si un de ses 3 points est absent ou peu fiable.
    """
    confidence = confidence or {}
    angles: Dict[str, Optional[float]] = {}
    for joint, (a, b, c) in JOINT_TRIPLETS.items():
        if all(_visible(p, keypoints, confidence, min_conf) for p in (a, b, c)):
            angles[joint] = angle_between(keypoints[a], keypoints[b], keypoints[c])
        else:
            angles[joint] = None
    return angles


def _mean(*values: Optional[float]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return float(sum(vals) / len(vals)) if vals else None


def compute_posture_features(
    keypoints: Keypoints,
    confidence: Optional[Confidence] = None,
    min_conf: float = DEFAULT_MIN_CONF,
) -> Dict[str, Optional[float]]:
    """
    Toutes les mesures utilisées par la classification :

    - angles de chaque articulation (left_knee, right_hip, ...)
    - knee_angle / hip_angle     : moyenne gauche/droite (côtés visibles seulement)
    - trunk_inclination          : tronc vs verticale (0 = droit, 90 = couché)
    - thigh_inclination          : cuisse vs verticale (0 = debout, ~90 = assis)
    - leg_inclination            : hanche->cheville vs verticale
    - thigh_trunk_ratio          : longueur apparente cuisse / longueur tronc
                                   (petit = cuisses raccourcies par la perspective,
                                    typique d'une personne assise vue de face)
    """
    confidence = confidence or {}
    feats: Dict[str, Optional[float]] = dict(compute_joint_angles(keypoints, confidence, min_conf))

    feats["knee_angle"] = _mean(feats["left_knee"], feats["right_knee"])
    feats["hip_angle"] = _mean(feats["left_hip"], feats["right_hip"])

    shoulders = _mid_or_single("left_shoulder", "right_shoulder", keypoints, confidence, min_conf)
    hips = _mid_or_single("left_hip", "right_hip", keypoints, confidence, min_conf)
    knees = _mid_or_single("left_knee", "right_knee", keypoints, confidence, min_conf)
    ankles = _mid_or_single("left_ankle", "right_ankle", keypoints, confidence, min_conf)

    feats["trunk_inclination"] = inclination_from_vertical(hips, shoulders) if hips and shoulders else None
    feats["thigh_inclination"] = inclination_from_vertical(hips, knees) if hips and knees else None
    feats["leg_inclination"] = inclination_from_vertical(hips, ankles) if hips and ankles else None

    if hips and shoulders and knees:
        trunk_len = distance(hips, shoulders)
        feats["thigh_trunk_ratio"] = distance(hips, knees) / trunk_len if trunk_len > 1e-9 else None
    else:
        feats["thigh_trunk_ratio"] = None

    return feats
