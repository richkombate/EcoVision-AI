"""EcoVision AI — Détection et segmentation de déchets environnementaux par Computer Vision.

Modules :
    config, utils, structures       : configuration, E/S, structures de données
    data_acquisition                : TACO + jeu synthétique de secours
    data_preparation                : nettoyage, harmonisation des labels, split sans fuite
    eda                             : analyse exploratoire (statistiques & propriétés visuelles)
    preprocessing                   : prétraitement / augmentation OpenCV
    baseline_opencv                 : modèle 1 (HSV + contours)
    yolo_models                     : modèles 2 & 3 (YOLO détection / segmentation)
    seg_models, segmentation_torch  : modèle 4 (U-Net / DeepLabV3 PyTorch)
    metrics, evaluation, robustness : métriques, comparaison, tests de robustesse
    inference, postprocessing       : inférence CPU unifiée
    visualization                   : figures
    train, evaluate                 : points d'entrée CLI (python -m src.train / src.evaluate)
"""

__version__ = "1.0.0"
