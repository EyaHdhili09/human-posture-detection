# Human Posture Detection

Détection et analyse des postures humaines à partir d'images :
détection des articulations (YOLOv8-Pose), reconstruction du squelette,
calcul des angles articulaires et classification de la posture
(debout, assis, accroupi, penché, allongé).

Technologies : Python, PyTorch, YOLOv8-Pose (Ultralytics), OpenCV, Streamlit.

## Architecture

```
Image ──► [Partie A] detect_pose() ──► keypoints + confiance
                                          │
                                          ▼
          [Partie B] angles.py ──► classification.py ──► posture
                                          │
                                          ▼
                       app/streamlit_app.py (image + squelette + angles + posture)
```

| Dossier | Contenu | Responsable |
|---|---|---|
| `detection/` | Modèle YOLOv8-Pose, inférence, évaluation (OKS) | Nada Bizid |
| `analysis/` | Angles, classification, visualisation, données simulées, évaluation | Eya Hedhili |
| `app/` | Interface Streamlit | Eya Hedhili |
| `tests/` | Tests unitaires (pytest) | Les deux |
| `results/` | Captures d'écran et résultats choisis | Les deux |
| `docs/` | Contrat d'intégration, difficultés techniques | Les deux |

## Installation

```bash
git clone https://github.com/<organisation-ou-user>/human-posture-detection.git
cd human-posture-detection
python -m venv .venv
# Windows : .venv\Scripts\activate     macOS/Linux : source .venv/bin/activate
pip install -r requirements.txt
```

## Utilisation

```bash
streamlit run app/streamlit_app.py      # interface (http://localhost:8501)
pytest                                  # tests
python -m analysis.evaluate --images data/test_images --out results/evaluation
```

Sans le module `detection/inference.py`, l'application fonctionne en mode
« Données simulées ».

## Partie B — Analyse des postures

### Angles calculés

| Mesure | Points utilisés | Interprétation |
|---|---|---|
| Genou | hanche – genou – cheville | 180° = jambe tendue |
| Hanche | épaule – hanche – genou | 180° = corps droit |
| Coude | épaule – coude – poignet | 180° = bras tendu |
| Épaule | coude – épaule – hanche | 0° = bras le long du corps |
| Inclinaison du tronc | milieu hanches → milieu épaules vs verticale | 0° = droit, 90° = couché |
| Inclinaison des cuisses | milieu hanches → milieu genoux vs verticale | 0° = debout, ~90° = assis |
| Rapport cuisse / tronc | longueurs apparentes | < 0,45 = cuisses vers la caméra |

Angle au point B : `θ = arccos( (BA · BC) / (|BA| · |BC|) )`.
Un angle n'est calculé que si ses 3 points ont une confiance ≥ seuil (0,5 par défaut).

### Règles de classification (testées dans cet ordre)

| # | Posture | Condition |
|---|---|---|
| 1 | allongé | tronc ≥ 60° et jambes ≥ 60° par rapport à la verticale |
| 2 | accroupi | genou ≤ 80° et hanche ≤ 110° |
| 3 | assis (profil) | genou ≤ 135°, cuisse ≥ 45°, tronc ≤ 45° |
| 4 | assis (face) | rapport cuisse/tronc ≤ 0,45 et tronc ≤ 45° |
| 5 | penché | tronc ≥ 30° et genou ≥ 140° |
| 6 | debout | genou ≥ 150° et tronc ≤ 30° |
| – | indéterminé | aucune règle, ou keypoints essentiels manquants |

Les seuils sont regroupés dans `analysis/classification.py::THRESHOLDS`.

## Résultats

_À compléter : captures d'écran, matrice de confusion, exactitude par classe._

## Auteurs

- Nada Bizid — Computer Vision & Deep Learning (Partie A)
- Eya Hedhili — Posture Analysis & Application (Partie B)
