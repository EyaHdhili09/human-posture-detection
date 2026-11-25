import pytest

from analysis.angles import (
    angle_between,
    compute_joint_angles,
    compute_posture_features,
    inclination_from_vertical,
)
from analysis.mock_data import make_mock_pose


@pytest.mark.parametrize(
    "a, b, c, expected",
    [
        ((0, 0), (1, 0), (2, 0), 180.0),   # alignés -> membre tendu
        ((0, 0), (1, 0), (1, 1), 90.0),    # angle droit
        ((1, 0), (0, 0), (1, 1), 45.0),
        ((1, 0), (0, 0), (1, 0), 0.0),     # complètement replié
    ],
)
def test_angle_between(a, b, c, expected):
    assert angle_between(a, b, c) == pytest.approx(expected, abs=1e-6)


def test_angle_between_degenerate_returns_none():
    assert angle_between((1, 1), (1, 1), (2, 2)) is None


def test_inclination_from_vertical():
    assert inclination_from_vertical((0, 0), (0, -10)) == pytest.approx(0.0)
    assert inclination_from_vertical((0, 0), (10, 0)) == pytest.approx(90.0)
    assert inclination_from_vertical((0, 0), (10, -10)) == pytest.approx(45.0)
    assert inclination_from_vertical((0, 0), (-10, -10)) == pytest.approx(45.0)  # symétrique


def test_low_confidence_joint_is_ignored():
    kp, conf = make_mock_pose("debout")
    conf["left_knee"] = 0.1
    angles = compute_joint_angles(kp, conf, min_conf=0.5)
    assert angles["left_knee"] is None
    assert angles["right_knee"] is not None


def test_missing_keypoint_is_ignored():
    kp, conf = make_mock_pose("debout")
    del kp["right_ankle"]
    angles = compute_joint_angles(kp, conf)
    assert angles["right_knee"] is None


@pytest.mark.parametrize(
    "posture, knee, hip, trunk",
    [
        ("debout", 180, 180, 0),
        ("assis", 90, 85, 5),
        ("accroupi", 60, 70, 30),
        ("penché", 180, 110, 70),
    ],
)
def test_features_on_mock_poses(posture, knee, hip, trunk):
    kp, conf = make_mock_pose(posture)
    f = compute_posture_features(kp, conf)
    assert f["knee_angle"] == pytest.approx(knee, abs=1.0)
    assert f["hip_angle"] == pytest.approx(hip, abs=1.0)
    assert f["trunk_inclination"] == pytest.approx(trunk, abs=1.0)
