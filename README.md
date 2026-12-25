# ♻️ EcoVision AI — Détection et segmentation de déchets environnementaux par Computer Vision

![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO11-111F68)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-demo-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![Méthodologie](https://img.shields.io/badge/m%C3%A9thodologie-TDSP-0078D4)

> Localiser (**détection**) et délimiter au pixel près (**segmentation**) les déchets — plastiques, bouteilles, canettes,
> papiers, métaux, mégots — sur des photos prises en conditions réelles, comparer **quatre approches** de vision par
> ordinateur et mesurer leur **robustesse** face aux variations d'environnement (éclairage, flou, bruit, échelle, occlusion).

Projet de bout en bout structuré selon le cycle **TDSP** (*Team Data Science Process*) : compréhension métier → acquisition
et EDA approfondie → modélisation (augmentation, entraînement, évaluation, robustesse) → déploiement (démonstrateur Streamlit)
→ acceptation (vérification automatique des critères de succès).

---

## Sommaire
- [Problématique et cas d'usage](#problématique-et-cas-dusage)
- [Architecture du projet](#architecture-du-projet)
- [Méthodologie TDSP](#méthodologie-tdsp)
- [Données](#données)
- [Modèles comparés](#modèles-comparés)
- [Évaluation et tests de robustesse](#évaluation-et-tests-de-robustesse)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Résultats](#résultats)
- [Tests logiciels](#tests-logiciels)
- [Limites et perspectives](#limites-et-perspectives)
- [Références](#références)

---

## Problématique et cas d'usage

La pollution par les déchets abandonnés est un enjeu environnemental (sols, cours d'eau, littoral), sanitaire (caniveaux
obstrués) et économique (coût de collecte). L'inventaire manuel sur photos, vidéos de caméras fixes ou images de drones est
lent et peu reproductible. Automatiser la localisation et le contour des déchets permet de **quantifier les volumes**, de
**cibler les zones d'accumulation** et d'**aider à la décision** (priorisation des tournées, suivi de campagnes de nettoyage).

| Utilisateur | Besoin | Sortie du système |
|---|---|---|
| Services de propreté urbaine | prioriser les collectes | nombre de déchets par photo / zone |
| ONG et collectivités littorales | mesurer la pollution des plages | surface couverte, répartition par matériau |
| Gestion des eaux pluviales | repérer les caniveaux encombrés | alerte si surface de déchets > seuil |
| Filières de tri | estimer la composition | proportions plastique / métal / papier… |

**Classes cibles** (harmonisées à partir des 60 catégories TACO, logique « filière de tri ») :
`plastic` · `bottle_can` · `paper_cardboard` · `metal_glass` · `other`.

---

## Architecture du projet

```
ecovision-ai/
├── notebooks/
│   └── ecovision_ai.ipynb        # notebook principal — 5 phases TDSP (QUICK_MODE = True par défaut)
├── src/
│   ├── config.py                 # chemins, classes, profils smoke / quick / full
│   ├── utils.py                  # graines, device, E/S d'images robustes (chemins Windows accentués)
│   ├── structures.py             # Sample (vérité terrain) & Prediction (sortie normalisée de tous les modèles)
│   ├── data_acquisition.py       # téléchargement TACO + jeu synthétique de secours
│   ├── data_preparation.py       # nettoyage, harmonisation des labels, split sans fuite, export YOLO + masques
│   ├── eda.py                    # analyse exploratoire : statistiques & propriétés visuelles OpenCV
│   ├── preprocessing.py          # letterbox, CLAHE, augmentations conjointes image/masque, mosaïque
│   ├── baseline_opencv.py        # modèle ① : distance couleur au fond + HSV + contours
│   ├── yolo_models.py            # modèles ② et ③ : entraînement / validation ultralytics
│   ├── seg_models.py             # modèle ④ : U-Net léger, DeepLabV3-MobileNetV3
│   ├── segmentation_torch.py     # entraînement PyTorch (CE pondérée + Dice, AMP, early stopping)
│   ├── inference.py              # prédicteurs unifiés, chargés sur CPU
│   ├── postprocessing.py         # filtrage par confiance, NMS, masques → instances, résumé par catégorie
│   ├── metrics.py                # mAP, P/R/F1, IoU, Dice, analyse par taille, typologie d'erreurs
│   ├── evaluation.py             # comparaison des modèles, sensibilité aux seuils
│   ├── robustness.py             # 8 perturbations × 2 sévérités, rétention de performance
│   ├── visualization.py          # figures (annotations, comparaisons, heatmaps)
│   ├── train.py                  # CLI : python -m src.train   (GPU si disponible)
│   └── evaluate.py               # CLI : python -m src.evaluate (CPU)
├── tests/
│   ├── conftest.py
│   └── test_ecovision.py         # 55 tests : métriques, robustesse, unitaires, interface Streamlit
├── scripts/
│   └── smoke_test.py             # test à blanc : 4 images synthétiques, 1 epoch (~30 s CPU)
├── app.py                        # démonstrateur Streamlit (inférence CPU)
├── assets/examples/              # images d'exemple pour l'application
├── data/                         # rempli automatiquement (voir data/README.md)
├── models/                       # poids entraînés + model_registry.json
├── outputs/                      # metrics/ (CSV, JSON), figures/ (PNG), runs/ (logs YOLO), acceptance_report.md
├── .github/workflows/tests.yml   # intégration continue (pytest sur CPU)
├── requirements.txt
├── README.md
└── GITHUB_GUIDE.md
```

---

## Méthodologie TDSP

| Phase TDSP | Contenu | Notebook | Modules |
|---|---|---|---|
| **1. Business Understanding** | cas d'usage, classes cibles, **critères de succès chiffrés** définis avant la modélisation | §1 | `config` |
| **2. Data Acquisition & Understanding** | ingestion automatisée, nettoyage, harmonisation, split sans fuite, **EDA approfondie** | §2 | `data_acquisition`, `data_preparation`, `eda` |
| **3. Modeling** | augmentation, entraînement des 4 modèles, évaluation multi-tests, robustesse, tests pytest | §3 | `preprocessing`, `baseline_opencv`, `yolo_models`, `segmentation_torch`, `metrics`, `evaluation`, `robustness` |
| **4. Deployment** | poids + métriques + figures sauvegardés, benchmark CPU, fonction d'inférence, app Streamlit | §4 | `inference`, `app.py` |
| **5. Customer Acceptance** | vérification ✅/❌ des critères, synthèse générée depuis les résultats, limites, recommandations | §5 | — |

**EDA (phase 2)** : nombre d'images / objets, déséquilibre des classes, contrôle de stratification par split, catégories
source, résolutions et ratios d'aspect, objets par image, **taille relative des objets** (small / medium / large, seuils COCO),
ratio des boîtes, position spatiale, co-occurrences, grille d'exemples annotés (boîtes + masques), **propriétés visuelles
OpenCV** (luminosité, contraste, saturation, colorfulness de Hasler-Süsstrunk, teinte dominante, **netteté par variance du
Laplacien**), images extrêmes, couleur des déchets et **contraste objet/fond ΔE (LAB)**, synthèse automatique chiffrée.

---

## Données

- **Source principale : [TACO](http://tacodataset.org/)** (*Trash Annotations in Context*, Proença & Simões 2020) —
  1 500 photos de déchets en contexte réel, annotations COCO (polygones de segmentation + boîtes).
  Les annotations sont téléchargées depuis [GitHub](https://github.com/pedropro/TACO), les images (miniatures 640 px) depuis
  l'hébergement officiel ; les fichiers déjà présents ne sont jamais re-téléchargés.
- **Repli automatique** : sans réseau, un **jeu synthétique** procédural (arrière-plans herbe / bitume / sable / pavés,
  gradients d'éclairage, ombres, flou, bruit) au même format COCO est généré : le pipeline reste exécutable partout.
- **Nettoyage** : images corrompues ou absentes, incohérences d'orientation EXIF, doublons exacts (MD5), polygones dégénérés ou
  minuscules, objets multi-parties, labels non mappés — tout est comptabilisé dans `cleaning_report.json`.
- **Split sans fuite** : quasi-doublons détectés par **hachage perceptuel dHash** puis regroupés ; découpage **par groupe**
  et stratifié sur la classe dominante (`StratifiedGroupKFold`), vérifié par une assertion (aucune image, aucun groupe
  partagé entre train / val / test). Proportions : 70 / 15 / 15.

---

## Modèles comparés

| # | Modèle | Sortie | Implémentation | Rôle |
|---|---|---|---|---|
| ① | **Baseline OpenCV** | contours → boîtes + masques | distance LAB au fond estimé (médian), saturation HSV, morphologie, `cv2.findContours`, classe par règle de teinte ; calibration par recherche en grille | référence minimale sans apprentissage |
| ② | **YOLO détection** (`yolo11n.pt`) | boîtes + scores | ultralytics, fine-tuning depuis COCO | comptage / localisation temps réel |
| ③ | **YOLO-seg** (`yolo11n-seg.pt`) | boîtes + masques d'instances | ultralytics, fine-tuning depuis COCO | forme et surface de chaque déchet |
| ④ | **U-Net léger** (ou **DeepLabV3-MobileNetV3**) | masque sémantique 6 canaux | PyTorch : CE pondérée + Dice, AdamW + OneCycle, AMP, early stopping | segmentation pixel à pixel pure |

Les variantes `yolov8n`, `yolo11s`, `yolo26n`… se choisissent via `--yolo-det-weights` / `--yolo-seg-weights`, et
DeepLabV3 via `--seg-arch deeplabv3`.

### Séparation GPU / CPU
| Étape | Device | Commande |
|---|---|---|
| Entraînement | `cuda` si un GPU NVIDIA est détecté (AMP activé), sinon CPU | `python -m src.train` |
| Évaluation, robustesse | **CPU** (`device="cpu"`, `map_location="cpu"`) | `python -m src.evaluate` |
| Démonstrateur | **CPU** | `streamlit run app.py` |

---

## Évaluation et tests de robustesse

Toutes les approches renvoient la même structure `Prediction` et sont évaluées par **le même code de métriques**
(appariement glouton COCO, interpolation 101 points), recoupé avec la validation officielle ultralytics pour YOLO.

| Catégorie | Tests |
|---|---|
| **A. Performance** | Précision, Rappel, F1, mAP@0.5, mAP@0.5:0.95 (par classe et agnostique), IoU / Dice (déchet vs fond), mIoU ; AP par classe, **rappel par taille d'objet** ; **sensibilité au seuil de confiance** (courbes P/R/F1, seuil optimal F1) et au **seuil IoU** ; grille vérité terrain vs prédictions ; **typologie des erreurs** (FP fond / localisation / classe / doublon, FN) ; matrice de confusion pixel |
| **B. Robustesse** | 8 perturbations × 2 sévérités avec vérité terrain transformée de façon cohérente, rétention de performance, classement de résilience |
| **C. Unitaires (pytest)** | chargement/validation d'image (dimensions, canaux, NaN, fichiers corrompus, chemins accentués), IoU & Dice sur masques connus, filtrage par confiance, NMS, OpenCV, données, modèles |
| **D. Interface** | `streamlit.testing` : démarrage sans poids, détection sur exemple, aucun objet détecté, perturbation |

| Famille | Perturbation | Modérée | Sévère |
|---|---|---|---|
| Éclairage | faible lumière / ombre (gamma + gain) | ×0.55 | ×0.30 |
| | surexposition | ×1.5 | ×2.0 |
| Netteté & bruit | flou gaussien (défocalisation) | σ = 1.5 | σ = 3.5 |
| | flou de mouvement | 9 px | 21 px |
| | bruit capteur gaussien | σ = 15 | σ = 35 |
| Géométrie & échelle | perte de résolution | ×0.5 | ×0.25 |
| | rotation (polygones transformés exactement) | 10° | 25° |
| Occlusion | masquage partiel de chaque objet | 25 % | 50 % |

---

## Installation

Prérequis : Python 3.10 à 3.13, Git ; pour l'entraînement GPU, un GPU NVIDIA avec pilote récent.

```bash
git clone https://github.com/richkombate/EcoVision-AI.git
cd EcoVision-AI
python -m venv .venv
```

Activer l'environnement :

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate
```

**PyTorch avec CUDA (GPU NVIDIA)** — à installer *avant* le reste (sur Windows, la version PyPI par défaut est CPU-only).
Choisissez la commande adaptée à votre version de CUDA sur [pytorch.org/get-started](https://pytorch.org/get-started/locally/), par exemple :

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

Puis :

```bash
pip install -r requirements.txt
python -c "import torch; print('CUDA :', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
```

---

## Utilisation

### 1. Test à blanc (≈ 30 s, CPU) — à lancer en premier
```bash
python scripts/smoke_test.py              # 4 images synthétiques, 1 epoch, évaluation + robustesse
python scripts/smoke_test.py --notebook   # + exécution intégrale du notebook en mode smoke
pytest -q                                 # 55 tests
```

### 2. Notebook principal (recommandé)
```bash
jupyter lab notebooks/ecovision_ai.ipynb
```
Paramètres en tête de notebook : `QUICK_MODE` (True par défaut), `RUN_TRAINING`, `FORCE_RETRAIN`, `TRAIN_DEVICE`,
`DATA_SOURCE`, `RUN_ROBUSTNESS`, `RUN_UNIT_TESTS`, `EXPORT_ONNX`.

| Profil | Images TACO | YOLO | U-Net | Usage |
|---|---|---|---|---|
| `smoke` | 4 synthétiques | 1 epoch, 128 px | 1 epoch, 64 px | vérification technique |
| `quick` | 300 | 15 epochs, 416 px | 15 epochs, 256 px | itération rapide sur PC |
| `full` | 1 500 | 100 epochs, 640 px | 60 epochs, 384 px | résultats finaux (GPU) |

### 3. Ligne de commande
```bash
# Entraînement (GPU si disponible)
python -m src.train --mode full
python -m src.train --mode quick --models yolo_det,yolo_seg --epochs 50 --imgsz 640
python -m src.train --mode full --seg-arch deeplabv3 --yolo-det-weights yolo11s.pt --yolo-seg-weights yolo11s-seg.pt

# Évaluation complète sur CPU (métriques, figures, robustesse)
python -m src.evaluate --mode full
```

### 4. Démonstrateur Streamlit
```bash
streamlit run app.py
```
Chargement d'une image (ou exemple / image de test), choix du modèle, du seuil de confiance et du seuil IoU, simulation d'une
condition visuelle dégradée, affichage des boîtes, masques, comptage par catégorie, scores, surface couverte et temps
d'inférence. Fonctionne sans poids entraînés (baseline seule) et sans planter lorsqu'aucun déchet n'est détecté.

---

## Résultats

Mesures sur les 214 images du jeu de test, tirées de `outputs/metrics/comparison.csv` :

| Modèle | mAP@0.5 | mAP@0.5:0.95 | F1 | IoU (masque) | Latence CPU |
|---|---|---|---|---|---|
| Baseline OpenCV | 0,007 | 0,005 | 0,02 | 0,17 | 31 ms |
| YOLO11n détection | **0,228** | **0,158** | **0,35** | n/a | 35 ms |
| YOLO11n-seg | 0,222 | 0,152 | 0,31 | **0,27** | 65 ms |
| U-Net (PyTorch) | non évalué | non évalué | non évalué | non évalué | non évalué |

![Comparaison des modèles](outputs/figures/model_comparison.png)

- **Par classe** : les bouteilles et canettes sont les mieux détectées (AP@0.5 de 0,50), la classe « divers » reste la plus difficile (0,05).
- **Par taille** : YOLO détection retrouve 86 % des grands objets, mais 11 % des petits.
- **Robustesse** : YOLO détection garde en moyenne 89 % de sa performance sous perturbation. La surexposition sévère est le pire cas (69 %).

![Vérité terrain et prédictions](outputs/figures/gt_vs_pred.png)

Les figures et métriques sont régénérées par le notebook ou par `python -m src.evaluate`.

---

## Tests logiciels

```bash
pytest -q                 # 55 tests (~10 s)
pytest -q -k Robustness   # une catégorie
```
Une intégration continue GitHub Actions (`.github/workflows/tests.yml`) exécute la suite sur CPU à chaque push.

---

## Limites et perspectives

- TACO reste **modeste et déséquilibré** ; les **petits objets** (mégots, capsules) et les déchets **camouflés** (faible
  contraste avec le fond) concentrent les erreurs.
- La baseline OpenCV, efficace sur fond uniforme, s'effondre sur fonds texturés : elle illustre l'apport de l'apprentissage.
- Objets multi-parties simplifiés (plus grand polygone) ; perturbations simulées, non mesurées sur le terrain.
- **Pistes** : modèles `s`/`m` et `imgsz=1024` ou inférence par tuiles (SAHI) pour les petits objets ; données locales
  (caniveaux, plages) et Roboflow Universe ; augmentations ciblées sur les conditions les plus pénalisantes ;
  export ONNX / TensorRT ; suivi de dérive (luminosité, netteté) et ré-annotation active des images à faible confiance.

---

## Compétences mises en œuvre

Vision par ordinateur (détection, segmentation d'instances et sémantique) · PyTorch (architecture, boucle d'entraînement,
AMP, pertes déséquilibrées) · Ultralytics YOLO (fine-tuning, validation) · OpenCV (traitement d'image classique, morphologie,
métriques de qualité d'image) · ingénierie des données (nettoyage, hachage perceptuel, split sans fuite) · évaluation
rigoureuse (mAP COCO, IoU / Dice, analyse d'erreurs, robustesse) · tests (pytest, tests d'interface) · déploiement léger
(Streamlit, inférence CPU) · méthodologie TDSP.

---

## Références

- Proença, P. F., & Simões, P. (2020). *TACO: Trash Annotations in Context for Litter Detection*. arXiv:2003.06975.
- Jocher, G. et al. *Ultralytics YOLO* — https://docs.ultralytics.com/
- Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI.
- Chen, L.-C. et al. (2017). *Rethinking Atrous Convolution for Semantic Image Segmentation* (DeepLabV3). arXiv:1706.05587.
- Hasler, D., & Süsstrunk, S. (2003). *Measuring colourfulness in natural images*. SPIE.
- Microsoft. *Team Data Science Process* — https://learn.microsoft.com/azure/architecture/data-science-process/overview
- PyTorch Vision — https://pytorch.org/vision/stable/ · OpenCV — https://docs.opencv.org/

---

## Auteur

**Gountande KOMBATE** — Master Informatique option Intelligence artificielle et big-Data (IA & Big Data), École Polytechnique de Lomé, Université de Lomé.
<!-- Ajoutez ici vos liens : GitHub, LinkedIn -->

Licence du code : MIT (voir `LICENSE`). Les données TACO restent soumises à leur propre licence (voir le dépôt TACO).
