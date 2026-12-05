"""Chargement et configuration du modèle YOLOv8 Pose."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ultralytics import YOLO

# Dossier par défaut des poids (human-posture-detection/weights/)
WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"

# Variantes disponibles de YOLOv8 Pose (du plus léger au plus précis).
# Chiffres officiels Ultralytics sur COCO val2017, image 640 px.
MODEL_VARIANTS = {
    "n": {"file": "yolov8n-pose.pt", "params_M": 3.3, "mAP50_95_pose": 50.4},
    "s": {"file": "yolov8s-pose.pt", "params_M": 11.6, "mAP50_95_pose": 60.0},
    "m": {"file": "yolov8m-pose.pt", "params_M": 26.4, "mAP50_95_pose": 65.0},
    "l": {"file": "yolov8l-pose.pt", "params_M": 44.4, "mAP50_95_pose": 67.6},
    "x": {"file": "yolov8x-pose.pt", "params_M": 69.4, "mAP50_95_pose": 69.2},
}


@dataclass
class DetectorConfig:
    """Paramètres du détecteur.

    variant      : taille du modèle ("n", "s", "m", "l", "x").
    weights      : chemin explicite vers un fichier .pt (prioritaire sur variant).
    conf         : score minimal pour garder une personne détectée.
    iou          : seuil IoU de la suppression des non-maxima (NMS).
    kpt_conf     : confiance minimale pour considérer un point clé comme fiable.
                   En dessous, le point est renvoyé à None (articulation cachée
                   ou hors image) pour ne pas fausser le calcul des angles.
    imgsz        : taille d'entrée du réseau (640 = taille d'entraînement).
    device       : "cpu", "cuda", "0"... ; None = choix automatique.
    max_det      : nombre maximal de personnes par image.
    """

    variant: str = "n"
    weights: Optional[str] = None
    conf: float = 0.25
    iou: float = 0.7
    kpt_conf: float = 0.5
    imgsz: int = 640
    device: Optional[str] = None
    max_det: int = 20
    extra: dict = field(default_factory=dict)

    def weights_path(self) -> str:
        if self.weights:
            return str(self.weights)
        if self.variant not in MODEL_VARIANTS:
            raise ValueError(f"Variante inconnue '{self.variant}'. Choix : {list(MODEL_VARIANTS)}")
        local = WEIGHTS_DIR / MODEL_VARIANTS[self.variant]["file"]
        # Si le fichier n'est pas présent localement, Ultralytics le télécharge
        # automatiquement à partir de son nom.
        return str(local) if local.exists() else MODEL_VARIANTS[self.variant]["file"]


def load_model(config: DetectorConfig | None = None) -> YOLO:
    """Charge le modèle YOLOv8 Pose correspondant à la configuration."""
    config = config or DetectorConfig()
    model = YOLO(config.weights_path())
    if model.task != "pose":
        raise ValueError(f"Le modèle chargé est de type '{model.task}', pas 'pose'.")
    return model


def model_summary(model: YOLO) -> dict:
    """Résumé chiffré du modèle (pour le rapport)."""
    torch_model = model.model
    n_params = sum(p.numel() for p in torch_model.parameters())
    n_layers = len(list(torch_model.modules()))
    head = torch_model.model[-1]
    return {
        "task": model.task,
        "parameters": n_params,
        "parameters_M": round(n_params / 1e6, 2),
        "modules": n_layers,
        "num_keypoints": getattr(head, "kpt_shape", (17, 3))[0],
        "keypoint_shape": tuple(getattr(head, "kpt_shape", (17, 3))),
        "strides": [int(s) for s in getattr(head, "stride", [])],
        "classes": dict(model.names),
    }
