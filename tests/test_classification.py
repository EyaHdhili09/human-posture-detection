import numpy as np
import pytest

from analysis.classification import POSTURES, classify_from_features, classify_posture
from analysis.keypoints import COCO_KEYPOINTS, from_yolo_array, normalize_detections
from analysis.mock_data import blank_canvas, make_front_sitting_pose, make_mock_pose
from analysis.visualization import draw_pose


@pytest.mark.parametrize("posture", ["debout", "assis", "accroupi", "penché", "allongé"])
def test_mock_postures_are_classified_correctly(posture):
    kp, conf = make_mock_pose(posture)
    assert classify_posture(kp, conf).label == posture


def test_front_view_sitting_is_detected():
    kp, conf = make_front_sitting_pose()
    assert classify_posture(kp, conf).label == "assis"


def test_reasons_are_given():
    kp, conf = make_mock_pose("penché")
    res = classify_posture(kp, conf)
    assert len(res.reasons) >= 1


def test_no_shoulders_gives_undetermined():
    kp, conf = make_mock_pose("debout")
    for name in ("left_shoulder", "right_shoulder"):
        conf[name] = 0.0
    assert classify_posture(kp, conf).label == "indéterminé"


def test_legs_out_of_frame_gives_undetermined():
    kp, conf = make_mock_pose("debout")
    for name in ("left_knee", "right_knee", "left_ankle", "right_ankle"):
        conf[name] = 0.0
    assert classify_posture(kp, conf).label == "indéterminé"


def test_one_side_hidden_still_works():
    kp, conf = make_mock_pose("assis")
    for name in ("left_hip", "left_knee", "left_ankle"):
        conf[name] = 0.0
    assert classify_posture(kp, conf).label == "assis"


def test_ambiguous_features_give_undetermined():
    f = {"knee_angle": 120, "hip_angle": 150, "trunk_inclination": 20,
         "thigh_inclination": 20, "leg_inclination": 10, "thigh_trunk_ratio": 0.8}
    assert classify_from_features(f).label == "indéterminé"


def test_normalize_single_and_multi_person():
    kp, conf = make_mock_pose("debout")
    assert len(normalize_detections(kp, conf)) == 1
    assert len(normalize_detections([kp, kp], [conf, conf])) == 2
    assert len(normalize_detections([kp], None)) == 1
    assert normalize_detections(None) == []


def test_from_yolo_array_marks_zero_points_as_missing():
    xy = np.ones((17, 2)) * 50
    xy[13] = [0, 0]  # left_knee non détecté
    kp, conf = from_yolo_array(xy, np.ones(17))
    assert list(kp) == COCO_KEYPOINTS
    assert conf["left_knee"] == 0.0


def test_draw_pose_returns_image_of_same_shape():
    img = blank_canvas()
    kp, conf = make_mock_pose("debout")
    out = draw_pose(img, kp, conf, {"left_knee": 180.0}, "debout", person_id=1)
    assert out.shape == img.shape
    assert not np.array_equal(out, img)  # quelque chose a été dessiné


def test_missing_keypoints_as_none_do_not_crash():
    """detect_pose (Partie A) renvoie None pour un point non fiable : rien ne doit planter,
    même avec un seuil de confiance plus bas que celui du détecteur."""
    from analysis.visualization import draw_pose
    from analysis.mock_data import blank_canvas
    kp, conf = make_mock_pose("debout")
    kp = dict(kp)
    kp["left_knee"] = None
    conf = dict(conf)
    conf["left_knee"] = 0.2
    people = normalize_detections(kp, conf)
    res = classify_posture(*people[0], min_conf=0.1)
    assert res.label in POSTURES
    draw_pose(blank_canvas(), people[0][0], people[0][1], res.features, res.label, person_id=1, min_conf=0.1)


def test_assis_au_sol_jambes_tendues():
    """Assis par terre, jambes tendues : genou ~170° mais jambes horizontales -> assis, pas debout."""
    from analysis.classification import classify_from_features
    feats = {"knee_angle": 170.0, "hip_angle": 70.0, "trunk_inclination": 23.0,
             "thigh_inclination": 85.0, "leg_inclination": 86.0, "thigh_trunk_ratio": 0.9}
    assert classify_from_features(feats).label == "assis"
