"""Configuration centrale du projet EcoVision AI.

Toutes les constantes (chemins, classes, hyper-paramètres) sont regroupées ici
pour garantir la reproductibilité. Trois profils d'exécution sont disponibles :

* ``smoke`` : test à blanc ultra-rapide (4 images synthétiques, 1 epoch, CPU) ;
* ``quick`` : exécution rapide sur PC (sous-échantillon, peu d'epochs) ;
* ``full``  : entraînement complet (GPU NVIDIA recommandé).

Le profil peut être forcé via la variable d'environnement ``ECOVISION_MODE``.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------- #
# Chemins
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
ASSETS_DIR = PROJECT_ROOT / "assets"
EXAMPLES_DIR = ASSETS_DIR / "examples"

# --------------------------------------------------------------------------- #
# Classes cibles (harmonisées à partir des 60 catégories TACO)
# --------------------------------------------------------------------------- #
CLASS_NAMES: list[str] = ["plastic", "bottle_can", "paper_cardboard", "metal_glass", "other"]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_LABELS_FR: dict[str, str] = {
    "plastic": "Plastique (sacs, films, emballages)",
    "bottle_can": "Bouteille / canette",
    "paper_cardboard": "Papier / carton",
    "metal_glass": "Métal / verre",
    "other": "Déchets divers",
}
CLASS_SHORT_FR: dict[str, str] = {
    "plastic": "Plastique",
    "bottle_can": "Bouteille/canette",
    "paper_cardboard": "Papier/carton",
    "metal_glass": "Métal/verre",
    "other": "Divers",
}
# Couleurs RGB (lisibles et distinctes, y compris pour daltoniens)
CLASS_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "plastic": (0, 114, 178),
    "bottle_can": (230, 159, 0),
    "paper_cardboard": (0, 158, 115),
    "metal_glass": (204, 121, 167),
    "other": (213, 94, 0),
}

MODEL_KEYS = ["baseline_opencv", "yolo_det", "yolo_seg", "seg_torch"]
MODEL_DISPLAY_NAMES: dict[str, str] = {
    "baseline_opencv": "Baseline OpenCV (HSV + contours)",
    "yolo_det": "YOLO détection (boîtes)",
    "yolo_seg": "YOLO-seg (instances)",
    "seg_torch": "Segmentation PyTorch (U-Net / DeepLabV3)",
}

# Seuils de taille relative (aire objet / aire image), équivalents COCO à 640 px
# small < 32² px, medium < 96² px, large sinon.
SIZE_THRESHOLDS = (32**2 / 640**2, 96**2 / 640**2)


@dataclass
class Config:
    """Hyper-paramètres et options d'exécution."""

    mode: str = "quick"
    seed: int = 42
    work_root: str | None = None  # racine alternative (tests) pour data/, models/, outputs/

    # ---- Données ----------------------------------------------------------
    data_source: str = "auto"  # auto | taco | synthetic
    dataset_name: str = "ecovision"
    max_images: int | None = 300  # sous-échantillon TACO (None = tout)
    n_synthetic: int = 160  # taille du jeu synthétique de secours
    synthetic_size: tuple[int, int] = (640, 480)  # (largeur, hauteur)
    max_image_side: int = 1280  # redimensionnement à la préparation
    min_object_area_px: float = 16.0  # objets plus petits = annotations parasites
    dedup_hamming: int = 4  # seuil dHash pour les quasi-doublons
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    download_workers: int = 8

    # ---- YOLO (ultralytics) -----------------------------------------------
    yolo_det_weights: str = "yolo11n.pt"
    yolo_seg_weights: str = "yolo11n-seg.pt"
    yolo_pretrained: bool = True
    yolo_imgsz: int = 416
    yolo_epochs: int = 15
    yolo_batch: int = 16
    yolo_patience: int = 20
    yolo_workers: int = 2
    yolo_plots: bool = True
    yolo_augment: dict[str, Any] = field(
        default_factory=lambda: {
            "hsv_h": 0.015, "hsv_s": 0.6, "hsv_v": 0.4,  # couleur / luminosité
            "degrees": 10.0, "translate": 0.1, "scale": 0.5,  # géométrie
            "fliplr": 0.5, "flipud": 0.1,
            "mosaic": 1.0, "mixup": 0.05, "close_mosaic": 5,
        }
    )

    # ---- Segmentation sémantique PyTorch ----------------------------------
    seg_arch: str = "unet"  # unet | deeplabv3
    seg_pretrained_backbone: bool = True  # (DeepLabV3 uniquement)
    seg_img_size: int = 256
    seg_epochs: int = 15
    seg_batch: int = 8
    seg_lr: float = 1e-3
    seg_weight_decay: float = 1e-4
    seg_base_channels: int = 16
    seg_patience: int = 10
    seg_workers: int = 0 if os.name == "nt" else 2

    # ---- Évaluation -------------------------------------------------------
    conf_threshold: float = 0.25
    match_iou: float = 0.5
    nms_iou: float = 0.6
    eval_max_images: int | None = None
    robustness_max_images: int | None = 40
    min_component_area: int = 30  # composantes connexes U-Net / baseline (px)

    # ------------------------------------------------------------------ #
    @property
    def run_tag(self) -> str:
        return "smoke" if self.mode == "smoke" else ""

    def _root(self, default: Path, name: str) -> Path:
        return Path(self.work_root) / name if self.work_root else default

    @property
    def dataset_dir(self) -> Path:
        return self._root(PROCESSED_DIR, "data/processed") / self.dataset_name

    @property
    def raw_dir(self) -> Path:
        return self._root(RAW_DIR, "data/raw")

    @property
    def models_dir(self) -> Path:
        env = os.environ.get("ECOVISION_MODELS_DIR")
        if env:
            return Path(env)
        base = self._root(MODELS_DIR, "models")
        return base / self.run_tag if self.run_tag else base

    @property
    def outputs_dir(self) -> Path:
        base = self._root(OUTPUTS_DIR, "outputs")
        return base / self.run_tag if self.run_tag else base

    @property
    def figures_dir(self) -> Path:
        return self.outputs_dir / "figures"

    @property
    def metrics_dir(self) -> Path:
        return self.outputs_dir / "metrics"

    @property
    def runs_dir(self) -> Path:
        return self.outputs_dir / "runs"

    @property
    def data_yaml(self) -> Path:
        return self.dataset_dir / "data.yaml"

    def model_path(self, key: str) -> Path:
        names = {
            "baseline_opencv": "baseline_opencv.json",
            "yolo_det": "yolo_det.pt",
            "yolo_seg": "yolo_seg.pt",
            "seg_torch": "seg_torch.pt",
        }
        return self.models_dir / names[key]

    def make_dirs(self) -> None:
        for d in (self.dataset_dir, self.models_dir, self.figures_dir,
                  self.metrics_dir, self.runs_dir, self.raw_dir):
            d.mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["synthetic_size"] = list(self.synthetic_size)
        return d

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


PRESETS: dict[str, dict[str, Any]] = {
    "smoke": dict(
        data_source="synthetic", dataset_name="ecovision_smoke", max_images=4, n_synthetic=4,
        synthetic_size=(256, 192), yolo_pretrained=False, yolo_imgsz=128, yolo_epochs=1,
        yolo_batch=2, yolo_workers=0, yolo_plots=False, seg_img_size=64, seg_epochs=1,
        seg_batch=2, seg_workers=0, seg_base_channels=8, seg_pretrained_backbone=False,
        robustness_max_images=1, eval_max_images=None,
    ),
    "quick": dict(),  # valeurs par défaut de la dataclass
    "full": dict(
        max_images=None, n_synthetic=600, yolo_imgsz=640, yolo_epochs=100, yolo_batch=16,
        yolo_patience=30, yolo_workers=4, seg_img_size=384, seg_epochs=60, seg_batch=8,
        seg_base_channels=32, seg_patience=15, robustness_max_images=None,
    ),
}


def get_config(mode: str | None = None, **overrides: Any) -> Config:
    """Construit la configuration pour un profil (``smoke``/``quick``/``full``).

    L'ordre de priorité est : ``overrides`` > variable ``ECOVISION_MODE`` > ``mode``.
    """
    env_mode = os.environ.get("ECOVISION_MODE")
    mode = (env_mode or mode or "quick").lower()
    if mode not in PRESETS:
        raise ValueError(f"Mode inconnu '{mode}'. Choix : {list(PRESETS)}")
    params: dict[str, Any] = {"mode": mode, **PRESETS[mode]}
    valid = {f.name for f in fields(Config)}
    for k, v in overrides.items():
        if k not in valid:
            raise KeyError(f"Paramètre de configuration inconnu : {k}")
        if v is not None:
            params[k] = v
    return Config(**params)
