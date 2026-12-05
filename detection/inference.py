"""Pipeline de détection des points clés — interface publique de la Partie A.

Contrat avec la Partie B (analyse des postures) :

    keypoints, confidence = detect_pose(image)

    keypoints  : dict {nom_articulation: (x, y) ou None}
    confidence : dict {nom_articulation: score entre 0 et 1}

Les coordonnées sont en pixels dans l'image d'origine (origine en haut à
gauche, x vers la droite, y vers le bas). Un point vaut None quand sa
confiance est inférieure au seuil ``kpt_conf`` (articulation cachée, hors
image ou incertaine) : la Partie B doit donc ignorer les angles qui
utilisent un point None.

Pour les images contenant plusieurs personnes, utiliser ``detect_poses``
qui renvoie une liste de ``PersonPose``.
"""

from __future__ import annotations

import io
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import cv2
import numpy as np

from .keypoints import KEYPOINT_NAMES
from .model import DetectorConfig, load_model

ImageInput = Union[str, Path, np.ndarray, bytes, Any]  # Any : PIL.Image, UploadedFile Streamlit


# --------------------------------------------------------------------------- #
# Structures de données
# --------------------------------------------------------------------------- #
@dataclass
class PersonPose:
    """Pose d'une personne détectée."""

    person_id: int
    bbox: tuple                      # (x1, y1, x2, y2) en pixels
    score: float                     # confiance de la détection de la personne
    keypoints: dict                  # {nom: (x, y) ou None}
    confidence: dict                 # {nom: score 0..1}
    raw_keypoints: list = field(repr=False, default_factory=list)  # [[x, y, conf]] x17, sans filtrage

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @property
    def visible_count(self) -> int:
        return sum(1 for v in self.keypoints.values() if v is not None)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["keypoints"] = {k: (list(v) if v is not None else None) for k, v in self.keypoints.items()}
        d["bbox"] = list(self.bbox)
        return d


@dataclass
class PoseResult:
    """Résultat complet pour une image."""

    persons: list
    image_size: tuple                # (largeur, hauteur)
    inference_ms: float              # temps du réseau seul
    total_ms: float                  # pré-traitement + réseau + post-traitement

    def main_person(self) -> Optional[PersonPose]:
        """Personne principale = plus grande boîte englobante."""
        return max(self.persons, key=lambda p: p.area) if self.persons else None

    def to_dict(self) -> dict:
        return {
            "image_size": list(self.image_size),
            "inference_ms": round(self.inference_ms, 2),
            "total_ms": round(self.total_ms, 2),
            "num_persons": len(self.persons),
            "persons": [p.to_dict() for p in self.persons],
        }


# --------------------------------------------------------------------------- #
# Chargement des images (chemin, tableau OpenCV, octets, PIL, Streamlit)
# --------------------------------------------------------------------------- #
def load_image(image: ImageInput) -> np.ndarray:
    """Convertit l'entrée en image BGR (convention OpenCV) de type uint8.

    Accepte : chemin de fichier, np.ndarray (BGR ou niveaux de gris),
    octets bruts (bytes), PIL.Image, ou fichier importé Streamlit
    (``st.file_uploader``).
    """
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.exists():
            raise FileNotFoundError(f"Fichier introuvable : {image}")
        # np.fromfile + imdecode : fonctionne aussi avec les chemins accentués
        # sous Windows, contrairement à cv2.imread.
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            # Formats non gérés par OpenCV (AVIF, HEIC...) : essai avec Pillow
            try:
                from PIL import Image
                try:
                    import pillow_heif  # optionnel, pour les photos iPhone .heic
                    pillow_heif.register_heif_opener()
                except ImportError:
                    pass
                with Image.open(path) as im:
                    img = cv2.cvtColor(np.array(im.convert("RGB")), cv2.COLOR_RGB2BGR)
            except Exception as e:  # noqa: BLE001
                raise ValueError(f"Format d'image non supporté : {path.name} ({e})") from e
        return img

    if isinstance(image, np.ndarray):
        img = image
    elif isinstance(image, (bytes, bytearray)):
        img = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    elif hasattr(image, "read") and not hasattr(image, "convert"):
        # Fichier ouvert / UploadedFile de Streamlit
        data = image.read()
        if hasattr(image, "seek"):
            image.seek(0)
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    elif hasattr(image, "convert"):
        # PIL.Image -> RGB -> BGR
        img = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    else:
        raise TypeError(f"Type d'image non supporté : {type(image)}")

    if img is None:
        raise ValueError("Image illisible (format non reconnu).")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


# --------------------------------------------------------------------------- #
# Détecteur
# --------------------------------------------------------------------------- #
class PoseDetector:
    """Encapsule YOLOv8 Pose : chargé une seule fois, réutilisé pour chaque image."""

    def __init__(self, config: DetectorConfig | None = None, **overrides):
        self.config = config or DetectorConfig()
        for k, v in overrides.items():
            setattr(self.config, k, v)
        self.model = load_model(self.config)

    def predict(self, image: ImageInput) -> PoseResult:
        t0 = time.perf_counter()
        img = load_image(image)
        h, w = img.shape[:2]
        c = self.config
        results = self.model.predict(
            img, conf=c.conf, iou=c.iou, imgsz=c.imgsz, device=c.device,
            max_det=c.max_det, classes=[0], verbose=False, **c.extra,
        )
        r = results[0]
        persons = self._parse(r)
        total_ms = (time.perf_counter() - t0) * 1000
        return PoseResult(
            persons=persons,
            image_size=(w, h),
            inference_ms=float(r.speed.get("inference", 0.0)),
            total_ms=total_ms,
        )

    def _parse(self, r) -> list:
        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            return []
        kpts = r.keypoints.data.cpu().numpy()      # (N, 17, 3) : x, y, conf
        boxes = r.boxes.xyxy.cpu().numpy()          # (N, 4)
        scores = r.boxes.conf.cpu().numpy()         # (N,)
        persons = []
        for i in range(len(boxes)):
            kp, cf = {}, {}
            for j, name in enumerate(KEYPOINT_NAMES):
                x, y, s = (float(v) for v in kpts[i, j])
                cf[name] = round(s, 4)
                kp[name] = (round(x, 1), round(y, 1)) if s >= self.config.kpt_conf else None
            persons.append(PersonPose(
                person_id=i,
                bbox=tuple(round(float(v), 1) for v in boxes[i]),
                score=round(float(scores[i]), 4),
                keypoints=kp,
                confidence=cf,
                raw_keypoints=kpts[i].round(2).tolist(),
            ))
        # tri : la plus grande personne en premier, puis renumérotation
        persons.sort(key=lambda p: p.area, reverse=True)
        for i, p in enumerate(persons):
            p.person_id = i
        return persons


# --------------------------------------------------------------------------- #
# Fonctions simples (contrat avec la Partie B)
# --------------------------------------------------------------------------- #
_DEFAULT_DETECTOR: Optional[PoseDetector] = None


def get_detector(**overrides) -> PoseDetector:
    """Détecteur partagé (évite de recharger le modèle à chaque appel)."""
    global _DEFAULT_DETECTOR
    if _DEFAULT_DETECTOR is None or overrides:
        _DEFAULT_DETECTOR = PoseDetector(**overrides)
    return _DEFAULT_DETECTOR


def detect_poses(image: ImageInput, detector: PoseDetector | None = None) -> PoseResult:
    """Détecte toutes les personnes de l'image."""
    return (detector or get_detector()).predict(image)


def detect_pose(image: ImageInput, detector: PoseDetector | None = None):
    """Détecte la personne principale (la plus grande) de l'image.

    Input  : image (chemin, tableau BGR, octets, PIL ou fichier Streamlit)
    Output : (keypoints, confidence)
             keypoints  = {"left_shoulder": (x, y), ..., "left_ankle": None, ...}
             confidence = {"left_shoulder": 0.98, ...}
             Deux dictionnaires vides si aucune personne n'est détectée.
    """
    main = detect_poses(image, detector).main_person()
    if main is None:
        return {}, {}
    return main.keypoints, main.confidence
