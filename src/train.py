"""Entraînement de tous les modèles — à lancer sur le PC équipé du GPU NVIDIA.

Exemples ::

    python -m src.train                                  # profil quick, tous les modèles, cuda si dispo
    python -m src.train --mode full                      # entraînement complet
    python -m src.train --models yolo_det,yolo_seg --epochs 80 --imgsz 640
    python -m src.train --mode smoke --device cpu        # test à blanc (4 images, 1 epoch)

Les poids sont écrits dans ``models/`` ; l'inférence / l'évaluation / Streamlit les
rechargent ensuite sur CPU.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from typing import Any, Sequence

from .baseline_opencv import OpenCVBaseline
from .config import MODEL_DISPLAY_NAMES, MODEL_KEYS, Config, get_config
from .data_acquisition import acquire_dataset
from .data_preparation import is_prepared, load_prepared, load_samples, prepare_dataset
from .utils import get_device, get_logger, hardware_summary, load_json, save_json, set_seed, timer

log = get_logger()


def prepare_data(cfg: Config, force: bool = False) -> dict[str, Any]:
    """Acquisition + préparation (réutilise le cache si les données sont déjà prêtes)."""
    if is_prepared(cfg) and not force:
        log.info("Données déjà préparées : %s", cfg.dataset_dir)
        return load_prepared(cfg)
    return prepare_dataset(cfg, acquire_dataset(cfg), force=force)


def train_baseline(cfg: Config, max_images: int = 40) -> dict[str, Any]:
    """« Entraînement » de la baseline = calibration par recherche en grille (CPU)."""
    samples = load_samples(cfg.dataset_dir, "train", max_n=max_images, seed=cfg.seed)
    model = OpenCVBaseline()
    res = model.fit(samples)
    model.save(cfg.model_path("baseline_opencv"))
    return {"weights": cfg.model_path("baseline_opencv"), **res}


def run_training(cfg: Config, models: Sequence[str] = tuple(MODEL_KEYS), device: str = "auto",
                 force_data: bool = False) -> dict[str, Any]:
    cfg.make_dirs()
    set_seed(cfg.seed)
    device = get_device(device)
    log.info("Profil=%s | device d'entraînement=%s | %s", cfg.mode, device, hardware_summary())
    prepare_data(cfg, force=force_data)
    reg_path = cfg.models_dir / "model_registry.json"
    registry = load_json(reg_path) if reg_path.is_file() else {}
    results: dict[str, Any] = {}
    for key in models:
        if key not in MODEL_KEYS:
            raise ValueError(f"Modèle inconnu : {key} (choix : {MODEL_KEYS})")
        log.info("=== %s ===", MODEL_DISPLAY_NAMES[key])
        with timer(f"Entraînement {key}") as t:
            if key == "baseline_opencv":
                res = train_baseline(cfg)
                dev = "cpu"
            elif key in ("yolo_det", "yolo_seg"):
                from .yolo_models import train_yolo
                res = train_yolo(cfg, "detect" if key == "yolo_det" else "segment", device)
                dev = device
            else:
                from .segmentation_torch import train_segmentation
                res = train_segmentation(cfg, device)
                res.pop("history", None)
                dev = device
        results[key] = res
        registry[key] = {"weights": str(cfg.model_path(key)), "trained_on": dev, "mode": cfg.mode,
                         "seconds": round(t["seconds"], 1), "date": datetime.now().isoformat(timespec="seconds"),
                         "epochs": cfg.yolo_epochs if key.startswith("yolo") else (cfg.seg_epochs if key == "seg_torch" else None)}
        save_json(registry, reg_path)
    cfg.save(cfg.models_dir / "config_used.json")
    log.info("Entraînement terminé. Registre : %s", reg_path)
    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EcoVision AI — entraînement des modèles (GPU si disponible)")
    p.add_argument("--mode", default=None, choices=["smoke", "quick", "full"])
    p.add_argument("--models", default="all", help="liste séparée par des virgules ou 'all' : " + ",".join(MODEL_KEYS))
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--epochs", type=int, default=None, help="epochs YOLO et segmentation")
    p.add_argument("--yolo-epochs", type=int, default=None)
    p.add_argument("--seg-epochs", type=int, default=None)
    p.add_argument("--imgsz", type=int, default=None, help="taille d'image YOLO")
    p.add_argument("--batch", type=int, default=None, help="batch YOLO")
    p.add_argument("--seg-arch", default=None, choices=["unet", "deeplabv3"])
    p.add_argument("--data-source", default=None, choices=["auto", "taco", "synthetic"])
    p.add_argument("--max-images", type=int, default=None, help="0 = toutes les images TACO")
    p.add_argument("--yolo-det-weights", default=None, help="ex. yolo11s.pt, yolov8n.pt, yolo26n.pt")
    p.add_argument("--yolo-seg-weights", default=None, help="ex. yolo11s-seg.pt, yolov8n-seg.pt")
    p.add_argument("--no-pretrained", action="store_true", help="entraîner YOLO depuis zéro")
    p.add_argument("--force-data", action="store_true", help="refaire la préparation des données")
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    a = build_parser().parse_args(argv)
    cfg = get_config(
        a.mode, yolo_epochs=a.yolo_epochs or a.epochs, seg_epochs=a.seg_epochs or a.epochs, yolo_imgsz=a.imgsz,
        yolo_batch=a.batch, seg_arch=a.seg_arch, data_source=a.data_source, max_images=a.max_images,
        yolo_det_weights=a.yolo_det_weights, yolo_seg_weights=a.yolo_seg_weights,
        yolo_pretrained=False if a.no_pretrained else None,
    )
    models = MODEL_KEYS if a.models == "all" else [m.strip() for m in a.models.split(",") if m.strip()]
    return run_training(cfg, models, a.device, a.force_data)


if __name__ == "__main__":
    main()
