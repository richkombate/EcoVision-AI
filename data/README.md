# Données

Ce dossier est rempli **automatiquement** par le notebook ou par `python -m src.train` — rien à télécharger à la main.

```
data/
├── raw/
│   ├── taco/                 # annotations.json (GitHub pedropro/TACO) + images/ (miniatures 640 px)
│   └── synthetic/            # jeu synthétique de secours (généré si TACO est inaccessible)
└── processed/
    └── ecovision/            # jeu nettoyé, harmonisé (5 classes) et découpé
        ├── images/{train,val,test}/
        ├── labels/{train,val,test}/   # format YOLO (polygones normalisés)
        ├── masks/{train,val,test}/    # masques sémantiques PNG (0 = fond, c+1 = classe c)
        ├── images.csv, objects.csv, cleaning_report.json
        └── data.yaml                  # configuration ultralytics
```

## Sources

| Source | Usage | Lien |
|---|---|---|
| **TACO** — Trash Annotations in Context | source principale (1 500 images, 60 catégories, polygones COCO) | http://tacodataset.org/ · https://github.com/pedropro/TACO |
| Jeu synthétique EcoVision | repli hors-ligne et tests à blanc | `src/data_acquisition.py` |
| Roboflow Universe (litter / waste) | extension possible (export « YOLOv8 ») | https://universe.roboflow.com/ |
| Kaggle (Garbage classification, TACO) | extension possible | https://www.kaggle.com/datasets |
| Open Images (Bottle, Tin can, Plastic bag…) | extension possible | https://storage.googleapis.com/openimages/web/index.html |

## Utiliser un TACO déjà téléchargé

Placez `annotations.json` dans `data/raw/taco/` et les images dans `data/raw/taco/images/batch_*/…` (même arborescence que
le dépôt TACO) : les fichiers présents ne sont pas re-téléchargés. Les annotations étant exprimées dans la résolution
d'origine, les coordonnées sont automatiquement remises à l'échelle des images disponibles.
