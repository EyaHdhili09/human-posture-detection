"""Tests de la Partie A.   Lancer : pytest tests/ -v"""

from pathlib import Path

import numpy as np
import pytest

from detection import KEYPOINT_NAMES, detect_pose, detect_poses, draw_skeleton, load_image
from detection.evaluation import compute_oks

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / "data" / "test_images" / "bus.jpg"


def test_contrat_detect_pose():
    """Le format de sortie respecte le contrat avec la Partie B."""
    kp, cf = detect_pose(str(IMG))
    assert set(kp) == set(KEYPOINT_NAMES) == set(cf)
    for name, pt in kp.items():
        assert 0.0 <= cf[name] <= 1.0
        if pt is not None:
            assert len(pt) == 2 and all(isinstance(v, float) for v in pt)
    assert kp["left_shoulder"] is not None   # épaule visible sur l'image de test


def test_plusieurs_personnes():
    res = detect_poses(str(IMG))
    assert len(res.persons) >= 3
    areas = [p.area for p in res.persons]
    assert areas == sorted(areas, reverse=True)   # personne principale en premier


def test_formats_entree():
    """Chemin, tableau BGR, octets et PIL donnent le même résultat."""
    from PIL import Image
    ref, _ = detect_pose(str(IMG))
    arr = load_image(str(IMG))
    for src in (arr, IMG.read_bytes(), Image.open(IMG)):
        kp, _ = detect_pose(src)
        assert kp["left_shoulder"] == pytest.approx(ref["left_shoulder"], abs=2)


def test_image_sans_personne():
    kp, cf = detect_pose(np.full((480, 640, 3), 127, np.uint8))
    assert kp == {} and cf == {}


def test_visualisation():
    img = load_image(str(IMG))
    out = draw_skeleton(img, detect_poses(img).persons)
    assert out.shape == img.shape and not np.array_equal(out, img)


def test_oks():
    gt = np.zeros((17, 3)); gt[:, 0] = np.arange(17) * 10; gt[:, 2] = 2
    assert compute_oks(gt[:, :2], gt, area=10000) == pytest.approx(1.0)
    shifted = gt[:, :2] + 20
    assert 0 < compute_oks(shifted, gt, area=10000) < 1
    assert compute_oks(shifted, gt, area=40000) > compute_oks(shifted, gt, area=10000)
