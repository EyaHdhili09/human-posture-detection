"""
Dessin du squelette, des angles et de la posture sur l'image (OpenCV, format BGR).
"""

from __future__ import annotations

from typing import Dict, Optional

import cv2
import numpy as np

from analysis.angles import DEFAULT_MIN_CONF
from analysis.keypoints import SKELETON, Confidence, Keypoints

COLOR_LEFT = (255, 128, 0)     # bleu (BGR)
COLOR_RIGHT = (0, 128, 255)    # orange
COLOR_CENTER = (0, 200, 0)     # vert
COLOR_TEXT = (20, 20, 20)
LABEL_BG = (60, 60, 200)
# Couleur de l'étiquette selon la posture (BGR), identique aux couleurs de l'application
POSTURE_COLORS = {
    "debout": (227, 113, 0),
    "assis": (237, 58, 124),
    "accroupi": (178, 145, 8),
    "penché": (12, 88, 234),
    "allongé": (74, 163, 22),
    "indéterminé": (128, 114, 107),
}

ANGLES_TO_DRAW = ["left_knee", "right_knee", "left_hip", "right_hip", "left_elbow", "right_elbow"]


def _color(a: str, b: str):
    if a.startswith("left") and b.startswith("left"):
        return COLOR_LEFT
    if a.startswith("right") and b.startswith("right"):
        return COLOR_RIGHT
    return COLOR_CENTER


def draw_pose(
    image: np.ndarray,
    keypoints: Keypoints,
    confidence: Optional[Confidence] = None,
    angles: Optional[Dict[str, Optional[float]]] = None,
    label: Optional[str] = None,
    person_id: Optional[int] = None,
    min_conf: float = DEFAULT_MIN_CONF,
) -> np.ndarray:
    """Renvoie une copie de l'image avec squelette, angles et étiquette de posture."""
    img = image.copy()
    confidence = confidence or {}
    h, w = img.shape[:2]
    scale = max(0.4, min(w, h) / 800)
    thick = max(2, int(3 * scale))

    def ok(name):
        return keypoints.get(name) is not None and confidence.get(name, 1.0) >= min_conf

    def pt(name):
        x, y = keypoints[name]
        return int(round(x)), int(round(y))

    for a, b in SKELETON:
        if ok(a) and ok(b):
            cv2.line(img, pt(a), pt(b), _color(a, b), thick, cv2.LINE_AA)

    for name in keypoints:
        if ok(name):
            cv2.circle(img, pt(name), thick + 2, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, pt(name), thick + 2, (0, 0, 0), 1, cv2.LINE_AA)

    if angles:
        vis_x = [keypoints[n][0] for n in keypoints if ok(n)]
        center_x = sum(vis_x) / len(vis_x) if vis_x else 0
        for joint in ANGLES_TO_DRAW:
            val = angles.get(joint)
            if val is None or not ok(joint):
                continue
            x, y = pt(joint)
            dx = 10 if x >= center_x else -45  # texte placé côté extérieur du corps
            org = (x + int(dx * scale), y - 6)
            fs = 0.5 * scale + 0.15
            # contour blanc puis texte noir : lisible sur fond clair comme sombre
            cv2.putText(img, f"{val:.0f}", org, cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 4, cv2.LINE_AA)
            cv2.putText(img, f"{val:.0f}", org, cv2.FONT_HERSHEY_SIMPLEX, fs, COLOR_TEXT, 1, cv2.LINE_AA)

    if label:
        visible = [pt(n) for n in keypoints if ok(n)]
        if visible:
            xs, ys = zip(*visible)
            text = f"#{person_id} {label}" if person_id is not None else label
            font_scale = 0.6 * scale + 0.2
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
            x0 = int(min(max(0, min(xs)), max(0, w - tw - 8)))  # l'étiquette reste dans l'image
            y0 = int(max(th + 8, min(ys) - 12))
            bg = POSTURE_COLORS.get(label, LABEL_BG)
            cv2.rectangle(img, (x0, y0 - th - 8), (x0 + tw + 8, y0 + 4), bg, -1)
            cv2.putText(img, text, (x0 + 4, y0 - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                        (255, 255, 255), 2, cv2.LINE_AA)
    return img
