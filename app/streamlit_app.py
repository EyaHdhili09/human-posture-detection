"""
Interface Streamlit — Human Posture Detection.

Lancement (depuis la racine du dépôt) :
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.angles import JOINT_TRIPLETS  # noqa: E402
from analysis.classification import classify_posture  # noqa: E402
from analysis.keypoints import normalize_detections  # noqa: E402
from analysis.mock_data import MOCK_CHOICES, blank_canvas, mock_detect_pose  # noqa: E402
from analysis.visualization import draw_pose  # noqa: E402

# Module de Nada Bizid : utilisé s'il existe, sinon on reste en mode simulé
try:
    from detection.inference import detect_pose  # type: ignore
    DETECTOR_AVAILABLE = True
    DETECTOR_ERROR = ""
except Exception as exc:  # module absent ou dépendance manquante
    detect_pose = None
    DETECTOR_AVAILABLE = False
    DETECTOR_ERROR = str(exc)

JOINT_LABELS = {
    "left_elbow": "Coude gauche", "right_elbow": "Coude droit",
    "left_shoulder": "Épaule gauche", "right_shoulder": "Épaule droite",
    "left_hip": "Hanche gauche", "right_hip": "Hanche droite",
    "left_knee": "Genou gauche", "right_knee": "Genou droit",
}
EXTRA_LABELS = {
    "trunk_inclination": "Inclinaison du tronc (vs verticale)",
    "thigh_inclination": "Inclinaison des cuisses (vs verticale)",
    "leg_inclination": "Inclinaison des jambes (vs verticale)",
}
POSTURE_EMOJI = {"debout": "🧍", "assis": "🪑", "accroupi": "🧎", "penché": "🙇", "allongé": "🛌", "indéterminé": "❓"}


def decode_upload(uploaded) -> np.ndarray | None:
    data = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)  # BGR


def analyse(image_bgr, keypoints, confidence, min_conf):
    people = normalize_detections(keypoints, confidence)
    annotated = image_bgr.copy()
    results = []
    for i, (kp, conf) in enumerate(people, start=1):
        res = classify_posture(kp, conf, min_conf)
        annotated = draw_pose(annotated, kp, conf, res.features, res.label, person_id=i, min_conf=min_conf)
        results.append(res)
    return annotated, results


def angles_table(features) -> pd.DataFrame:
    rows = [{"Mesure": JOINT_LABELS[j], "Angle (°)": features.get(j)} for j in JOINT_TRIPLETS]
    rows += [{"Mesure": lbl, "Angle (°)": features.get(k)} for k, lbl in EXTRA_LABELS.items()]
    df = pd.DataFrame(rows)
    df["Angle (°)"] = df["Angle (°)"].map(lambda v: "non visible" if v is None else f"{v:.1f}")
    return df


def main():
    st.set_page_config(page_title="Human Posture Detection", page_icon="🧍", layout="wide")
    st.title("Human Posture Detection")
    st.caption("Détection des articulations, calcul des angles et classification de la posture.")

    with st.sidebar:
        st.header("Paramètres")
        modes = ["Image importée", "Données simulées"] if DETECTOR_AVAILABLE else ["Données simulées", "Image importée"]
        mode = st.radio("Source", modes)
        min_conf = st.slider("Seuil de confiance des keypoints", 0.0, 1.0, 0.5, 0.05,
                             help="Les points avec une confiance inférieure sont ignorés.")
        st.divider()
        if DETECTOR_AVAILABLE:
            st.success("Modèle de détection chargé (detection/inference.py)")
        else:
            st.warning("Modèle de détection pas encore disponible : mode simulé.")

    image_bgr, keypoints, confidence = None, None, None

    if mode == "Données simulées":
        posture = st.selectbox("Posture simulée", MOCK_CHOICES)
        image_bgr = blank_canvas()
        keypoints, confidence = mock_detect_pose(image_bgr, posture)
    else:
        uploaded = st.file_uploader("Importer une image", type=["jpg", "jpeg", "png", "bmp", "webp"])
        if uploaded is None:
            st.info("Importe une image contenant une ou plusieurs personnes.")
            return
        image_bgr = decode_upload(uploaded)
        if image_bgr is None:
            st.error("Impossible de lire ce fichier image.")
            return
        if not DETECTOR_AVAILABLE:
            st.error("Le module detection/inference.py (Nada Bizid) n'est pas encore intégré. "
                     "Utilise le mode « Données simulées » en attendant.")
            st.caption(f"Détail : {DETECTOR_ERROR}")
            st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), caption="Image importée")
            return
        with st.spinner("Détection des articulations…"):
            keypoints, confidence = detect_pose(image_bgr)

    annotated, results = analyse(image_bgr, keypoints, confidence, min_conf)

    col_img, col_res = st.columns([3, 2])
    with col_img:
        if mode == "Image importée":
            t1, t2 = st.tabs(["Squelette", "Original"])
            with t1:
                st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
            with t2:
                st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
        else:
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
        ok, buf = cv2.imencode(".png", annotated)
        if ok:
            st.download_button("Télécharger l'image annotée", buf.tobytes(), "posture_resultat.png", "image/png")

    with col_res:
        if not results:
            st.warning("Aucune personne détectée.")
            return
        st.metric("Personnes détectées", len(results))
        for i, res in enumerate(results, start=1):
            with st.expander(f"{POSTURE_EMOJI.get(res.label, '')} Personne #{i} : **{res.label.upper()}**", expanded=(i == 1)):
                st.markdown("**Pourquoi cette posture ?**")
                for r in res.reasons:
                    st.markdown(f"- {r}")
                st.markdown("**Mesures articulaires**")
                st.dataframe(angles_table(res.features), hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
