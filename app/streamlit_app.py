"""
Interface Streamlit — Human Posture Detection.

Lancement (depuis la racine du dépôt) :
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.angles import JOINT_TRIPLETS  # noqa: E402
from analysis.classification import POSTURES, classify_posture  # noqa: E402
from analysis.keypoints import COCO_KEYPOINTS, normalize_detections  # noqa: E402
from analysis.mock_data import MOCK_CHOICES, blank_canvas, mock_detect_pose  # noqa: E402
from analysis.visualization import draw_pose  # noqa: E402

# Partie A (Nada Bizid) : utilisée si elle est installée, sinon seul le mode simulé est proposé
try:
    from detection.inference import PoseDetector  # type: ignore
    DETECTOR_AVAILABLE = True
    DETECTOR_ERROR = ""
except Exception as exc:  # module absent ou dépendance manquante (ultralytics, torch…)
    PoseDetector = None
    DETECTOR_AVAILABLE = False
    DETECTOR_ERROR = str(exc)

EXAMPLES_DIR = ROOT / "data" / "test_images"
IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]

# Couleurs des postures (mêmes teintes que les étiquettes dessinées sur l'image)
POSTURE_STYLE = {
    "debout": ("#0071E3", "#E1EDF9"),
    "assis": ("#7C3AED", "#EDE6FD"),
    "accroupi": ("#0891B2", "#DDF1F6"),
    "penché": ("#EA580C", "#FBECE3"),
    "allongé": ("#16A34A", "#DCF3E3"),
    "indéterminé": ("#6B7280", "#ECECEF"),
}

JOINT_LABELS = {
    "left_elbow": "Coude gauche", "right_elbow": "Coude droit",
    "left_shoulder": "Épaule gauche", "right_shoulder": "Épaule droite",
    "left_hip": "Hanche gauche", "right_hip": "Hanche droite",
    "left_knee": "Genou gauche", "right_knee": "Genou droit",
}
EXTRA_LABELS = {
    "trunk_inclination": "Inclinaison du tronc",
    "thigh_inclination": "Inclinaison des cuisses",
    "leg_inclination": "Inclinaison des jambes",
}

CSS = """
<style>
  .block-container { padding-top: 2.2rem; padding-bottom: 2rem; max-width: 1350px; }
  h1, h2, h3 { letter-spacing: -0.01em; }
  .hp-tag { color: #0071E3; font-size: 0.78rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; }
  .hp-title { font-size: 2.1rem; font-weight: 700; color: #1D1D1F; margin: 0.1rem 0 0.2rem 0; line-height: 1.15; }
  .hp-sub { color: #5D616D; font-size: 1rem; margin-bottom: 0.4rem; }
  .hp-status { display: inline-block; padding: 0.25rem 0.75rem; border-radius: 999px; font-size: 0.8rem; font-weight: 600; }
  .hp-badge { display: inline-block; padding: 0.2rem 0.7rem; border-radius: 999px; font-size: 0.85rem; font-weight: 700; }
  .hp-chip { display: inline-block; padding: 0.25rem 0.75rem; margin: 0 0.35rem 0.35rem 0; border-radius: 999px;
             font-size: 0.85rem; font-weight: 600; }
  .hp-person { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.35rem; }
  .hp-person-name { font-weight: 700; font-size: 1.02rem; color: #1D1D1F; }
  .hp-reasons { color: #3A3D45; font-size: 0.9rem; margin: 0.2rem 0 0.4rem 1.1rem; padding: 0; }
  .hp-empty { border: 1.5px dashed #C7C9CF; border-radius: 14px; padding: 2.2rem; text-align: center; color: #5D616D;
              background: #FFFFFF; }
  .hp-empty b { color: #1D1D1F; }
  .hp-step { display: inline-block; width: 1.6rem; height: 1.6rem; line-height: 1.6rem; border-radius: 50%;
             background: #0071E3; color: white; font-weight: 700; font-size: 0.85rem; margin-right: 0.4rem; }
  div[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #E3E3E8; border-radius: 12px; padding: 0.8rem 1rem; }
  section[data-testid="stSidebar"] .hp-legend { font-size: 0.85rem; }
</style>
"""


# --------------------------------------------------------------------------- #
# Détection
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_detector():
    """Modèle chargé une seule fois. kpt_conf=0 : on garde tous les points avec leur score,
    c'est le curseur de l'application qui décide lesquels sont utilisés."""
    return PoseDetector(kpt_conf=0.0)


@st.cache_data(show_spinner=False, max_entries=20)
def detect_people(image_bytes: bytes):
    """Toutes les personnes de l'image, triées de gauche à droite.
    Renvoie (liste de (keypoints, confidence), temps d'inférence en ms)."""
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    result = get_detector().predict(img)
    persons = sorted(result.persons, key=lambda p: p.bbox[0])
    people = []
    for p in persons:
        kp, conf = {}, {}
        for name, (x, y, s) in zip(COCO_KEYPOINTS, p.raw_keypoints):
            kp[name] = (float(x), float(y))
            conf[name] = float(s)
        people.append((kp, conf))
    return people, float(result.inference_ms)


def decode(image_bytes: bytes):
    return cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)  # BGR


# --------------------------------------------------------------------------- #
# Analyse et affichage
# --------------------------------------------------------------------------- #
def analyse(image_bgr, keypoints, confidence, min_conf, show_angles=True):
    people = normalize_detections(keypoints, confidence)
    annotated = image_bgr.copy()
    results = []
    for i, (kp, conf) in enumerate(people, start=1):
        res = classify_posture(kp, conf, min_conf)
        annotated = draw_pose(annotated, kp, conf, res.features if show_angles else None, res.label,
                              person_id=i, min_conf=min_conf)
        results.append(res)
    return annotated, results


def angles_table(features) -> pd.DataFrame:
    rows = [{"Mesure": JOINT_LABELS[j], "Angle": features.get(j)} for j in JOINT_TRIPLETS]
    rows += [{"Mesure": lbl, "Angle": features.get(k)} for k, lbl in EXTRA_LABELS.items()]
    df = pd.DataFrame(rows)
    df["Angle"] = df["Angle"].map(lambda v: "non visible" if v is None else f"{v:.0f}°")
    return df


def badge(label: str, css_class: str = "hp-badge", extra: str = "") -> str:
    fg, bg = POSTURE_STYLE.get(label, POSTURE_STYLE["indéterminé"])
    return f'<span class="{css_class}" style="color:{fg};background:{bg}">{label.capitalize()}{extra}</span>'


def header():
    left, right = st.columns([4, 1], vertical_alignment="center")
    with left:
        st.markdown('<div class="hp-tag">Vision par ordinateur · ISSAT Sousse</div>'
                    '<div class="hp-title">Human Posture Detection</div>'
                    '<div class="hp-sub">Importez une photo : l\'application repère chaque personne, '
                    'mesure ses angles articulaires et reconnaît sa posture.</div>', unsafe_allow_html=True)
    with right:
        if DETECTOR_AVAILABLE:
            st.markdown('<div style="text-align:right"><span class="hp-status" style="color:#16A34A;'
                        'background:#DCF3E3">● Détection active</span></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div style="text-align:right"><span class="hp-status" style="color:#EA580C;'
                        'background:#FBECE3">● Mode simulation</span></div>', unsafe_allow_html=True)


def sidebar():
    with st.sidebar:
        st.markdown("### Paramètres")
        modes = ["Photo", "Données simulées"] if DETECTOR_AVAILABLE else ["Données simulées", "Photo"]
        mode = st.radio("Source", modes, horizontal=True)
        min_conf = st.slider("Seuil de confiance des points", 0.0, 1.0, 0.5, 0.05,
                             help="Un point du corps dont le score est inférieur à ce seuil est ignoré. "
                                  "Plus bas : plus de points utilisés, mais moins fiables.")
        show_angles = st.toggle("Afficher les angles sur l'image", value=True)
        st.divider()
        st.markdown("**Postures reconnues**")
        st.markdown("".join(badge(p, "hp-chip") for p in POSTURES), unsafe_allow_html=True)
    return mode, min_conf, show_angles


def empty_state():
    st.markdown(
        '<div class="hp-empty">'
        '<div style="font-size:1.15rem;margin-bottom:0.9rem"><b>Aucune image pour le moment</b></div>'
        '<span class="hp-step">1</span>Importez une photo (une ou plusieurs personnes) &nbsp;&nbsp;'
        '<span class="hp-step">2</span>Réglez le seuil si besoin &nbsp;&nbsp;'
        '<span class="hp-step">3</span>Lisez la posture de chaque personne'
        '</div>', unsafe_allow_html=True)


def show_results(image_bgr, annotated, results, inference_ms=None, show_original=True):
    if not results:
        st.warning("Aucune personne détectée sur cette image. Essayez une photo où le corps est plus visible.")
        st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), width="stretch")
        return

    counts = Counter(r.label for r in results)
    recognised = sum(v for k, v in counts.items() if k != "indéterminé")
    m1, m2, m3 = st.columns(3)
    m1.metric("Personnes détectées", len(results))
    m2.metric("Postures reconnues", f"{recognised} / {len(results)}")
    m3.metric("Temps d'inférence", f"{inference_ms:.0f} ms" if inference_ms is not None else "—")
    st.markdown("".join(badge(lbl, "hp-chip", f" · {n}") for lbl, n in counts.most_common()), unsafe_allow_html=True)

    col_img, col_res = st.columns([3, 2], gap="large")
    with col_img:
        if show_original:
            t1, t2 = st.tabs(["Résultat", "Image originale"])
            with t1:
                st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width="stretch")
            with t2:
                st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), width="stretch")
        else:
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width="stretch")
        ok, buf = cv2.imencode(".png", annotated)
        if ok:
            st.download_button("Télécharger l'image annotée", buf.tobytes(), "posture_resultat.png", "image/png",
                               width="stretch")

    with col_res:
        st.markdown("#### Détail par personne")
        box = st.container(height=560, border=False) if len(results) > 2 else st.container(border=False)
        with box:
            for i, res in enumerate(results, start=1):
                with st.container(border=True):
                    st.markdown(f'<div class="hp-person"><span class="hp-person-name">Personne {i}</span>'
                                f'{badge(res.label)}</div>', unsafe_allow_html=True)
                    reasons = "".join(f"<li>{r}</li>" for r in res.reasons)
                    st.markdown(f'<ul class="hp-reasons">{reasons}</ul>', unsafe_allow_html=True)
                    with st.expander("Mesures articulaires"):
                        st.dataframe(angles_table(res.features), hide_index=True, width="stretch")


def main():
    st.set_page_config(page_title="Human Posture Detection", page_icon="🧍", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    header()
    mode, min_conf, show_angles = sidebar()

    if mode == "Données simulées":
        posture = st.selectbox("Posture simulée", MOCK_CHOICES)
        image_bgr = blank_canvas()
        keypoints, confidence = mock_detect_pose(image_bgr, posture)
        annotated, results = analyse(image_bgr, keypoints, confidence, min_conf, show_angles)
        show_results(image_bgr, annotated, results, show_original=False)
        return

    if not DETECTOR_AVAILABLE:
        st.error("Le module de détection (Partie A) n'a pas pu être chargé. "
                 "Utilisez le mode « Données simulées » ou installez les dépendances : pip install -r requirements.txt")
        st.caption(f"Détail : {DETECTOR_ERROR}")
        return

    up_col, ex_col = st.columns([3, 1], vertical_alignment="bottom")
    with up_col:
        uploaded = st.file_uploader("Importer une photo", type=IMAGE_TYPES)
    examples = sorted(p.name for p in EXAMPLES_DIR.glob("*") if p.suffix.lower().lstrip(".") in IMAGE_TYPES) \
        if EXAMPLES_DIR.exists() else []
    with ex_col:
        example = st.selectbox("ou une image d'exemple", ["—"] + examples)

    if uploaded is not None:
        image_bytes = uploaded.getvalue()
    elif example != "—":
        image_bytes = (EXAMPLES_DIR / example).read_bytes()
    else:
        empty_state()
        return

    image_bgr = decode(image_bytes)
    if image_bgr is None:
        st.error("Impossible de lire ce fichier image.")
        return

    with st.spinner("Détection des personnes et des articulations…"):
        people, inference_ms = detect_people(image_bytes)
    keypoints = [kp for kp, _ in people]
    confidence = [cf for _, cf in people]
    annotated, results = analyse(image_bgr, keypoints, confidence, min_conf, show_angles)
    show_results(image_bgr, annotated, results, inference_ms)


if __name__ == "__main__":
    main()
