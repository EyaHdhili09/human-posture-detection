"""Partie A — Détection des points clés humains avec YOLOv8 Pose.

Utilisation minimale (contrat avec la Partie B) :

    from detection import detect_pose
    keypoints, confidence = detect_pose("photo.jpg")
"""

from .inference import (PersonPose, PoseDetector, PoseResult, detect_pose,
                        detect_poses, get_detector, load_image)
from .keypoints import COCO_SIGMAS, KEYPOINT_INDEX, KEYPOINT_NAMES, KEYPOINT_NAMES_FR, SKELETON
from .model import DetectorConfig, load_model, model_summary
from .visualization import draw_skeleton, to_rgb

__all__ = [
    "detect_pose", "detect_poses", "PoseDetector", "PoseResult", "PersonPose",
    "DetectorConfig", "load_model", "model_summary", "load_image",
    "draw_skeleton", "to_rgb", "get_detector",
    "KEYPOINT_NAMES", "KEYPOINT_NAMES_FR", "KEYPOINT_INDEX", "SKELETON", "COCO_SIGMAS",
]
