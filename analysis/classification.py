"""
Classification des postures par règles géométriques.

Classes : debout, assis, accroupi, penché, allongé, indéterminé.

Les règles sont testées dans un ordre précis (de la plus spécifique à la plus
générale). La première règle satisfaite donne la posture.
Tous les seuils sont regroupés dans THRESHOLDS pour pouvoir les ajuster
facilement après les tests sur images réelles.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from analysis.angles import DEFAULT_MIN_CONF, compute_posture_features
from analysis.keypoints import Confidence, Keypoints

POSTURES = ["debout", "assis", "accroupi", "penché", "allongé", "indéterminé"]

THRESHOLDS = {
    # allongé : tronc ET jambes proches de l'horizontale
    "lying_trunk_min": 60.0,
    "lying_leg_min": 60.0,
    # accroupi : genoux très fléchis
    "squat_knee_max": 80.0,
    "squat_hip_max": 110.0,
    # assis (vue de profil) : genoux fléchis, cuisse proche de l'horizontale, tronc droit
    "sit_knee_max": 135.0,
    "sit_thigh_min": 45.0,
    "sit_trunk_max": 45.0,
    # assis (vue de face) : cuisses très raccourcies par la perspective
    "sit_front_ratio_max": 0.45,
    # penché : tronc incliné, jambes plutôt tendues
    "bend_trunk_min": 30.0,
    "bend_knee_min": 140.0,
    # debout : jambes tendues, tronc vertical
    "stand_knee_min": 150.0,
    "stand_trunk_max": 30.0,
    # debout : jambes (hanche -> cheville) proches de la verticale
    "stand_leg_max": 30.0,
    # assis au sol : jambes allongées au sol (horizontales) mais tronc relevé
    "floor_sit_leg_min": 60.0,
}


@dataclass
class PostureResult:
    label: str
    reasons: List[str] = field(default_factory=list)
    features: Dict[str, Optional[float]] = field(default_factory=dict)


def _fmt(v: Optional[float]) -> str:
    return "—" if v is None else f"{v:.0f}°"


def classify_from_features(features: Dict[str, Optional[float]], t: Dict[str, float] = THRESHOLDS) -> PostureResult:
    knee = features.get("knee_angle")
    hip = features.get("hip_angle")
    trunk = features.get("trunk_inclination")
    thigh = features.get("thigh_inclination")
    leg = features.get("leg_inclination")
    ratio = features.get("thigh_trunk_ratio")

    if trunk is None:
        return PostureResult("indéterminé", ["Épaules ou hanches non détectées : impossible de mesurer le tronc."], features)

    # 1. Allongé
    if leg is not None and trunk >= t["lying_trunk_min"] and leg >= t["lying_leg_min"]:
        return PostureResult(
            "allongé",
            [f"Tronc presque horizontal ({_fmt(trunk)} ≥ {t['lying_trunk_min']:.0f}°)",
             f"Jambes presque horizontales ({_fmt(leg)} ≥ {t['lying_leg_min']:.0f}°)"],
            features,
        )

    if knee is None:
        return PostureResult("indéterminé", ["Genoux non détectés : jambes probablement hors de l'image."], features)

    # 2. Accroupi
    if knee <= t["squat_knee_max"] and (hip is None or hip <= t["squat_hip_max"]):
        return PostureResult(
            "accroupi",
            [f"Genoux très fléchis ({_fmt(knee)} ≤ {t['squat_knee_max']:.0f}°)",
             f"Hanches fléchies ({_fmt(hip)})"],
            features,
        )

    # 3. Assis au sol, jambes tendues : jambes horizontales, tronc relevé
    #    (sinon l'angle du genou ~170° ferait croire à « debout »)
    if leg is not None and leg >= t["floor_sit_leg_min"] and trunk < t["lying_trunk_min"]:
        return PostureResult(
            "assis",
            [f"Jambes au sol, presque horizontales ({_fmt(leg)} ≥ {t['floor_sit_leg_min']:.0f}°)",
             f"Tronc relevé ({_fmt(trunk)} < {t['lying_trunk_min']:.0f}°) → assis par terre"],
            features,
        )

    # 3 bis. Assis (profil)
    if (knee <= t["sit_knee_max"] and thigh is not None and thigh >= t["sit_thigh_min"]
            and trunk <= t["sit_trunk_max"]):
        return PostureResult(
            "assis",
            [f"Genoux fléchis ({_fmt(knee)} ≤ {t['sit_knee_max']:.0f}°)",
             f"Cuisses proches de l'horizontale ({_fmt(thigh)} ≥ {t['sit_thigh_min']:.0f}°)",
             f"Tronc droit ({_fmt(trunk)} ≤ {t['sit_trunk_max']:.0f}°)"],
            features,
        )

    # 4. Assis (face) : la perspective écrase les cuisses
    if ratio is not None and ratio <= t["sit_front_ratio_max"] and trunk <= t["sit_trunk_max"]:
        return PostureResult(
            "assis",
            [f"Cuisses très courtes à l'image (ratio cuisse/tronc = {ratio:.2f} ≤ {t['sit_front_ratio_max']})",
             "→ cuisses orientées vers la caméra (personne assise vue de face)",
             f"Tronc droit ({_fmt(trunk)})"],
            features,
        )

    # 5. Penché
    if trunk >= t["bend_trunk_min"] and knee >= t["bend_knee_min"]:
        return PostureResult(
            "penché",
            [f"Tronc incliné ({_fmt(trunk)} ≥ {t['bend_trunk_min']:.0f}°)",
             f"Jambes plutôt tendues ({_fmt(knee)} ≥ {t['bend_knee_min']:.0f}°)"],
            features,
        )

    # 6. Debout
    if (knee >= t["stand_knee_min"] and trunk <= t["stand_trunk_max"]
            and (leg is None or leg <= t["stand_leg_max"])):
        return PostureResult(
            "debout",
            [f"Jambes tendues ({_fmt(knee)} ≥ {t['stand_knee_min']:.0f}°)",
             f"Jambes verticales ({_fmt(leg)} ≤ {t['stand_leg_max']:.0f}°)",
             f"Tronc vertical ({_fmt(trunk)} ≤ {t['stand_trunk_max']:.0f}°)"],
            features,
        )

    return PostureResult(
        "indéterminé",
        [f"Aucune règle satisfaite (genou {_fmt(knee)}, hanche {_fmt(hip)}, tronc {_fmt(trunk)})"],
        features,
    )


def classify_posture(
    keypoints: Keypoints,
    confidence: Optional[Confidence] = None,
    min_conf: float = DEFAULT_MIN_CONF,
) -> PostureResult:
    """Point d'entrée principal : keypoints -> posture + explications + mesures."""
    features = compute_posture_features(keypoints, confidence, min_conf)
    return classify_from_features(features)
