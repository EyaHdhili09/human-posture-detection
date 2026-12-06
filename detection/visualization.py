"""Visualisation des squelettes détectés (OpenCV)."""

from __future__ import annotations

import cv2
import numpy as np

from .keypoints import KEYPOINT_NAMES, SKELETON

# Couleurs BGR par groupe de segments
GROUP_COLORS = {
    "head": (200, 200, 200),
    "torso": (0, 215, 255),      # jaune-orangé
    "left_arm": (255, 128, 0),   # bleu
    "right_arm": (0, 0, 255),    # rouge
    "left_leg": (255, 0, 170),   # violet
    "right_leg": (0, 200, 0),    # vert
}
POINT_COLOR = (255, 255, 255)
BOX_COLOR = (60, 220, 60)


def draw_skeleton(image: np.ndarray, persons, show_boxes: bool = True,
                  show_labels: bool = True, show_low_conf: bool = False) -> np.ndarray:
    """Dessine squelettes, articulations et boîtes sur une copie de l'image (BGR).

    persons       : liste de PersonPose (ou un seul PersonPose).
    show_low_conf : si True, dessine aussi en pointillé gris les points
                    dont la confiance est sous le seuil (utile pour le débogage).
    """
    if not isinstance(persons, (list, tuple)):
        persons = [persons]
    out = image.copy()
    h, w = out.shape[:2]
    scale = max(1.0, min(h, w) / 480)          # épaisseurs adaptées à la résolution
    lw = max(2, int(2 * scale))
    r = max(3, int(3.5 * scale))

    for p in persons:
        if show_boxes:
            x1, y1, x2, y2 = (int(v) for v in p.bbox)
            cv2.rectangle(out, (x1, y1), (x2, y2), BOX_COLOR, max(1, lw // 2))
            if show_labels:
                label = f"#{p.person_id}  {p.score:.2f}"
                fs = 0.5 * scale
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
                cv2.rectangle(out, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), BOX_COLOR, -1)
                cv2.putText(out, label, (x1 + 3, max(th, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                            fs, (0, 0, 0), max(1, int(scale)), cv2.LINE_AA)

        kp = p.keypoints
        if show_low_conf and p.raw_keypoints:
            for j, name in enumerate(KEYPOINT_NAMES):
                if kp.get(name) is None:
                    x, y, _ = p.raw_keypoints[j]
                    if 0 <= x < w and 0 <= y < h and (x, y) != (0, 0):
                        cv2.circle(out, (int(x), int(y)), r, (128, 128, 128), 1, cv2.LINE_AA)

        for a, b, group in SKELETON:
            pa, pb = kp.get(a), kp.get(b)
            if pa is not None and pb is not None:
                cv2.line(out, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])),
                         GROUP_COLORS[group], lw, cv2.LINE_AA)
        for name in KEYPOINT_NAMES:
            pt = kp.get(name)
            if pt is not None:
                c = (int(pt[0]), int(pt[1]))
                cv2.circle(out, c, r, POINT_COLOR, -1, cv2.LINE_AA)
                cv2.circle(out, c, r, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """BGR -> RGB (pour st.image ou matplotlib)."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
