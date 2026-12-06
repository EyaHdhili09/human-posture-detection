# Partie A : détection des articulations humaines (Personne 1)

## 1. Dataset et prétraitement

### 1.1 Choix du dataset : COCO Keypoints

Nous utilisons **COCO Keypoints 2017** (Common Objects in Context), le dataset de référence pour l'estimation de pose humaine. Il contient environ 118 000 images d'entraînement (train2017) et 5 000 images de validation (val2017), avec plus de 250 000 personnes annotées. Les modèles YOLOv8 Pose officiels sont pré-entraînés sur ce dataset, ce qui nous permet d'utiliser directement leurs poids sans réentraînement.

Chaque personne est décrite par **17 points clés** : le nez, les yeux, les oreilles, les épaules, les coudes, les poignets, les hanches, les genoux et les chevilles.

| Index | Point clé | Index | Point clé |
|---|---|---|---|
| 0 | nez | 9 / 10 | poignet gauche / droit |
| 1 / 2 | œil gauche / droit | 11 / 12 | hanche gauche / droite |
| 3 / 4 | oreille gauche / droite | 13 / 14 | genou gauche / droit |
| 5 / 6 | épaule gauche / droite | 15 / 16 | cheville gauche / droite |
| 7 / 8 | coude gauche / droit | | |

### 1.2 Structure des annotations

Dans le fichier JSON original de COCO, chaque annotation de personne contient :

- `keypoints` : une liste de 51 valeurs, soit 17 triplets `(x, y, v)` ;
- `v` : un indicateur de visibilité. `v = 0` : point non annoté, `v = 1` : point annoté mais caché, `v = 2` : point annoté et visible ;
- `num_keypoints` : le nombre de points annotés ;
- `bbox` : la boîte englobante `[x, y, largeur, hauteur]` ;
- `area` : l'aire de la segmentation de la personne, utilisée comme échelle dans le calcul de l'OKS ;
- `iscrowd` : un drapeau pour les foules, qui sont ignorées lors de l'évaluation.

Ultralytics convertit ces annotations au **format YOLO-Pose** : un fichier `.txt` par image, avec une ligne par personne.

```
classe  cx  cy  w  h   x1 y1 v1   x2 y2 v2   ...   x17 y17 v17
```

Toutes les coordonnées y sont normalisées entre 0 et 1. Pour notre évaluation, nous avons utilisé **coco8-pose**, un sous-ensemble officiel de 8 images COCO (4 en « train » et 4 en « val ») déjà au format YOLO-Pose. Il contient 21 personnes annotées.

### 1.3 Prétraitement

Le prétraitement est réalisé par le pipeline (`detection/inference.py`) :

1. **Chargement universel** de l'image : chemin de fichier, tableau OpenCV, octets bruts, image PIL ou fichier importé depuis Streamlit. Toutes les entrées sont converties en BGR 8 bits, et les images en niveaux de gris ou avec canal alpha sont aussi converties.
2. **Letterbox** : l'image est redimensionnée à 640 px sur son plus grand côté, en gardant ses proportions, puis complétée par des bandes grises pour obtenir un carré de 640 × 640.
3. **Normalisation** : passage de BGR à RGB, valeurs divisées par 255, conversion en tenseur PyTorch.
4. **Post-traitement inverse** : les coordonnées prédites sont reconverties en pixels de l'image d'origine.

## 2. Architecture et fonctionnement de YOLOv8 Pose

![Architecture YOLOv8n-pose](figures/architecture_yolov8_pose.png)

YOLOv8 Pose est un détecteur **en une seule étape** (*single-stage*). En une seule passe du réseau, il détecte chaque personne et prédit ses 17 points clés. Il n'a pas besoin d'un détecteur de personnes séparé suivi d'un second réseau de pose, comme les approches *top-down* classiques (par exemple HRNet). C'est ce qui le rend rapide.

Le réseau comporte trois blocs :

- **Backbone (CSPDarknet avec modules C2f)** : il extrait des caractéristiques visuelles de plus en plus abstraites. Chaque convolution de pas 2 divise la résolution par deux. Le module **SPPF** (Spatial Pyramid Pooling Fast) agrège le contexte à plusieurs échelles. On obtient trois cartes : P3 (80 × 80, pas de 8), P4 (40 × 40, pas de 16) et P5 (20 × 20, pas de 32).
- **Neck (PAN-FPN)** : il fusionne ces cartes dans les deux sens. De haut en bas, l'information sémantique descend vers les cartes fines. De bas en haut, la précision spatiale remonte vers les cartes grossières. Chaque niveau combine ainsi « quoi » et « où ».
- **Head Pose (découplée, sans ancres)** : pour chacune des **8 400 cellules** (80² + 40² + 20²), trois branches indépendantes prédisent :
  - la **boîte** de la personne, avec la *Distribution Focal Loss* (4 × 16 valeurs) ;
  - le **score** « personne » ;
  - les **17 points clés** sous forme de `(x, y, confiance)`, soit 51 valeurs.

  La tête P3 détecte surtout les petites personnes, et la tête P5 les grandes.
- **Post-traitement** : les cellules dont le score est inférieur à 0,25 sont éliminées. La **NMS** (*Non-Maximum Suppression*, IoU 0,7) supprime ensuite les doublons. Chaque personne restante garde ses 17 points.

Pendant l'entraînement, la perte sur les points clés est fondée sur l'**OKS**. Une erreur de quelques pixels est donc plus pénalisée sur un œil que sur une hanche, et plus sur une petite personne que sur une grande.

| Variante | Paramètres | mAP pose COCO val2017 (officiel Ultralytics) |
|---|---|---|
| YOLOv8n-pose | 3,3 M | 50,4 |
| YOLOv8s-pose | 11,6 M | 60,0 |
| YOLOv8m-pose | 26,4 M | 65,0 |

Nous avons retenu **YOLOv8n-pose** par défaut pour l'application, car il offre le meilleur compromis vitesse/précision sur CPU (voir les résultats). La variante `s` reste disponible avec un seul paramètre (`variant="s"`).

## 3. Étapes de réalisation

1. **Environnement** : Python 3, PyTorch, Ultralytics (YOLOv8), OpenCV, NumPy et Matplotlib. Les tests ont été exécutés sur CPU (Intel Xeon, 2 cœurs).
2. **Module de définition** (`keypoints.py`) : noms des 17 points, segments du squelette, sigmas OKS de COCO.
3. **Chargement du modèle** (`model.py`) : configuration centralisée (variante, seuils, taille d'entrée, périphérique) et résumé chiffré du modèle.
4. **Pipeline d'inférence** (`inference.py`) : la classe `PoseDetector` charge le modèle une seule fois. La fonction `detect_pose(image)` respecte le **contrat avec la Partie B** :

   ```python
   keypoints, confidence = detect_pose(image)
   # keypoints  = {"left_shoulder": (163.2, 494.3), ..., "left_ear": None}
   # confidence = {"left_shoulder": 0.99, ..., "left_ear": 0.31}
   ```

   Un point dont la confiance est inférieure à 0,5 est renvoyé à `None`. La fonction `detect_poses` gère les images contenant plusieurs personnes, triées de la plus grande à la plus petite.
5. **Visualisation** (`visualization.py`) : dessin du squelette avec une couleur par membre (tronc, bras gauche/droit, jambe gauche/droite), des articulations et des boîtes avec leur score.
6. **Évaluation** (`evaluation.py`) : implémentation indépendante de l'OKS, de l'AP (style COCO), du PCK, d'un benchmark de vitesse et d'un test de robustesse. Les résultats sont recoupés avec l'évaluation officielle d'Ultralytics.
7. **Tests unitaires** (`tests/test_detection.py`) : format du contrat, multi-personnes, formats d'entrée, image sans personne, visualisation et calcul de l'OKS. Les 6 tests passent.

## 4. Résultats et analyse des performances

### 4.1 Métriques utilisées

- **OKS (Object Keypoint Similarity)** : l'équivalent de l'IoU pour les points clés, entre 0 et 1.

  OKS = Σᵢ exp(−dᵢ² / (2 s² kᵢ²)) · δ(vᵢ > 0) / Σᵢ δ(vᵢ > 0)

  - dᵢ : distance entre le point prédit et le point réel ;
  - s² : aire de la personne ;
  - kᵢ : tolérance propre à chaque articulation (2 × sigma COCO).

- **AP@[.50:.95]** : précision moyenne calculée pour des seuils d'OKS allant de 0,50 à 0,95 (c'est la métrique officielle COCO). **AP50** et **AP75** sont calculées aux seuils 0,50 et 0,75.
- **PCK@0.2** : pourcentage de points dont l'erreur est inférieure à 20 % de la diagonale de la boîte de la personne.
- **Temps d'inférence** : temps du réseau seul, moyenné sur 20 passages après 5 passages de préchauffage.

### 4.2 Précision : nano contre small

![Précision n vs s](figures/precision_n_vs_s.png)

| Métrique (coco8-pose val, 14 personnes) | YOLOv8n-pose | YOLOv8s-pose |
|---|---|---|
| AP@[.50:.95] (notre implémentation) | 0,43 | 0,51 |
| AP50 | 0,64 | 0,82 |
| Rappel à OKS ≥ 0,5 | 64 % | 86 % |
| OKS moyen des personnes retrouvées | 0,72 | 0,75 |
| PCK@0.2 | 98,0 % | 99,1 % |
| mAP pose 50-95 (évaluation Ultralytics) | 0,35 | 0,47 |
| Temps d'inférence CPU (640 px) | **72 ms** | 201 ms |

**Analyse :**

- Quand une personne est trouvée, ses articulations sont très bien localisées : 98 % des points sont à moins de 20 % de la taille du corps. La différence entre les deux modèles porte surtout sur le **rappel**, c'est-à-dire le nombre de personnes retrouvées : le modèle `s` trouve davantage de personnes petites ou partiellement cachées.
- Pour notre application, l'utilisateur importe en général une photo où la personne est grande et bien visible. Dans ce cas, le modèle `n` est suffisant et **2,8 fois plus rapide**.
- Notre implémentation et celle d'Ultralytics classent les modèles dans le même ordre. L'écart de valeur absolue s'explique par l'approximation de l'aire (voir la difficulté n° 2).

### 4.3 Précision par articulation

![OKS par articulation](figures/oks_par_articulation.png)

Les **yeux, le nez et les épaules** sont les mieux localisés (OKS entre 0,86 et 0,93) : ce sont des repères visuels nets et souvent visibles. Les **poignets** et les **chevilles** sont les plus difficiles : le poignet gauche n'obtient que 0,57. Ces articulations sont petites, bougent vite, sont souvent cachées par des objets ou par le corps lui-même, et sont parfois coupées par le bord de l'image. Ce résultat est important pour la Partie B : **les angles qui utilisent les poignets et les chevilles sont les moins fiables**.

### 4.4 Temps d'inférence

![Vitesse selon la taille](figures/vitesse_vs_taille.png)

Le temps de calcul augmente à peu près comme le carré de la taille d'entrée : il passe de 24 ms à 320 px à 172 ms à 960 px. La taille de 640 px correspond à la résolution d'entraînement : elle donne environ 13 images par seconde sur CPU, ce qui est largement suffisant pour une application d'analyse d'images. Sur GPU, ces temps seraient divisés par 10 à 20.

### 4.5 Robustesse

![Robustesse](figures/robustesse.png)

Nous avons appliqué sept dégradations à une image contenant 4 personnes. La prédiction sur l'image d'origine sert de référence.

Le modèle est **très robuste** aux changements de luminosité, de couleur et au bruit : l'OKS reste à 0,95 ou plus par rapport à la référence. Le **flou fort** est la dégradation la plus pénalisante (OKS de 0,89, et une personne perdue), suivi de la **basse résolution** (une personne perdue). Le miroir horizontal donne 0,92 : le modèle distingue correctement la gauche et la droite après retournement.

### 4.6 Visualisations

![Galerie](figures/galerie_squelettes.jpg)

Ces images montrent des cas variés : personnes debout, assises, à vélo, en mouvement, groupes et scène en noir et blanc. Les squelettes sont correctement reconstruits. Les erreurs visibles concernent les personnes coupées par le bord de l'image (difficulté n° 1) et les très petites personnes.

## 5. Difficultés techniques

### Difficulté n° 1 : articulations « inventées » sur les personnes tronquées ou cachées

**Problème.** YOLOv8 Pose prédit toujours 17 points pour chaque personne, même si une partie du corps est hors de l'image ou cachée. Sur une photo cadrée à mi-corps, le modèle place parfois des hanches ou des genoux plausibles mais faux. Par exemple, sur l'image de la femme qui coupe une pizza, le bas du corps est caché par la table, mais le modèle prédit quand même les deux hanches et les deux genoux. Si ces points étaient transmis tels quels, la Partie B calculerait des angles de genou ou de hanche sans aucun sens et classerait mal la posture.

**Solution.** Nous exploitons la **confiance par point** fournie par le modèle. Un seuil `kpt_conf = 0,5` remplace les points incertains par `None` dans la sortie de `detect_pose`, et la Partie B ignore les angles qui en dépendent. Les valeurs brutes restent disponibles (`raw_keypoints`) pour le débogage, et l'option `show_low_conf=True` de la visualisation les affiche en gris. Le seuil est un compromis :

- un seuil trop bas laisse passer des points inventés ;
- un seuil trop haut supprime des points réels mais flous.

La valeur de 0,5 a été choisie après observation des images de test. Sur l'image de la pizza, elle écarte correctement la hanche gauche (confiance 0,32) et les deux genoux (moins de 0,02). En revanche, la hanche droite, pourtant cachée, passe avec une confiance de 0,59. Le filtrage réduit donc fortement le problème, mais il ne l'élimine pas complètement. Il serait utile que la Partie B vérifie aussi la cohérence anatomique, par exemple qu'une hanche se trouve bien sous l'épaule correspondante.

### Difficulté n° 2 : évaluer le modèle de façon fiable sans le dataset COCO complet

**Problème.** Le dataset complet COCO 2017 pèse environ 20 Go. Il n'était pas téléchargeable dans notre environnement de travail. Nous avons donc évalué sur **coco8-pose** (8 images, 21 personnes). Cela pose trois limites :

1. l'échantillon est trop petit pour être statistiquement représentatif ;
2. ces 8 images proviennent de COCO *train2017*, sur lequel les poids officiels ont été entraînés, ce qui peut rendre certains résultats optimistes ;
3. le format YOLO-Pose ne contient pas l'aire de segmentation nécessaire à l'OKS. Nous l'avons approximée par 0,53 × l'aire de la boîte, la convention d'Ultralytics. C'est ce qui explique l'écart entre notre AP (0,43) et celui d'Ultralytics (0,35).

**Solution.**

- Nous avons **implémenté nous-mêmes l'OKS, l'AP et le PCK** (`evaluation.py`) pour bien comprendre ces métriques, et nous avons **recoupé** les résultats avec l'évaluation officielle `model.val()`. Les deux méthodes donnent le même classement des modèles.
- Pour la précision absolue, nous nous appuyons sur les **chiffres officiels sur COCO val2017** (50,4 pour `n`, 60,0 pour `s`).
- La commande `yolo pose val model=weights/yolov8n-pose.pt data=coco-pose.yaml` permet de refaire l'évaluation complète sur une machine disposant de l'espace disque nécessaire.
- Le test de robustesse complète cette évaluation sans nécessiter de nouvelles annotations.

## 6. Ressources et reproductibilité

- **Code** : dossier `detection/` du dépôt `human-posture-detection`.
- **Poids** : `weights/yolov8n-pose.pt`, poids officiels Ultralytics. Les autres variantes sont téléchargées automatiquement.
- **Données d'évaluation** : `datasets/coco8-pose/` (licence CC BY 4.0 de COCO).
- **Reproduire tous les résultats** :

  ```bash
  pip install -r requirements.txt
  yolo settings datasets_dir=$(pwd)/datasets
  python -m detection.run_experiments --data datasets/coco8-pose --yaml datasets/coco8-pose.yaml --images data/test_images
  python -m detection.make_figures
  pytest tests/ -v
  ```

- **Résultats bruts** : `results/metrics.json`. Les images annotées et les sorties JSON de chaque image se trouvent dans `results/visualisations/`.
- **Versions testées** : Python 3.13, PyTorch 2.15 (CPU), Ultralytics 8.4, OpenCV 5.0.
