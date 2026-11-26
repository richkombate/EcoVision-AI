"""Modèles 2 & 3 — YOLO détection (boîtes) et YOLO-seg (instances) via ultralytics.

* Entraînement : fine-tuning à partir de poids pré-entraînés COCO (``yolo11n.pt`` /
  ``yolo11n-seg.pt``) sur GPU NVIDIA si disponible (``device=0``), sinon CPU.
* Les meilleurs poids (``best.pt``) sont copiés dans ``models/yolo_det.pt`` et
  ``models/yolo_seg.pt`` ; les courbes et logs restent dans ``outputs/runs/``.
* Validation officielle ultralytics (mAP@0.5, mAP@0.5:0.95, P, R) — toujours sur CPU.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from .config import CLASS_NAMES, Config
from .utils import get_device, get_logger, save_json

log = get_logger()
os.environ.setdefault("YOLO_VERBOSE", "False")


def _ultra_device(device: str) -> str | int:
    return 0 if device == "cuda" else "cpu"


def resolve_weights(cfg: Config, task: str) -> str:
    """Poids de départ : pré-entraînés (.pt, téléchargés automatiquement) ou architecture vierge (.yaml)."""
    w = cfg.yolo_det_weights if task == "detect" else cfg.yolo_seg_weights
    return w if cfg.yolo_pretrained else w.replace(".pt", ".yaml")


def train_yolo(cfg: Config, task: str = "detect", device: str = "auto", verbose: bool = True) -> dict[str, Any]:
    """Fine-tuning YOLO (``task`` = ``detect`` ou ``segment``)."""
    from ultralytics import YOLO

    assert task in ("detect", "segment")
    device = get_device(device)
    key = "yolo_det" if task == "detect" else "yolo_seg"
    model = YOLO(resolve_weights(cfg, task), task=task)
    run_name = key
    workers = 0 if os.name == "nt" else cfg.yolo_workers
    batch = min(cfg.yolo_batch, 8) if device == "cuda" else cfg.yolo_batch
    plots = False if os.name == "nt" else cfg.yolo_plots
    augment_kwargs = {k: v for k, v in cfg.yolo_augment.items() if k not in ("workers", "plots")}
    log.info("Entraînement %s (%s) sur %s — %d epochs, imgsz=%d, batch=%d, workers=%d, plots=%s",
             key, resolve_weights(cfg, task), device, cfg.yolo_epochs, cfg.yolo_imgsz, batch, workers, plots)
    model.train(
        data=str(cfg.data_yaml), epochs=cfg.yolo_epochs, imgsz=cfg.yolo_imgsz, batch=batch,
        device=_ultra_device(device), workers=workers, patience=cfg.yolo_patience, seed=cfg.seed,
        deterministic=True, project=str(cfg.runs_dir.resolve()), name=run_name, exist_ok=True,
        plots=plots, verbose=verbose, amp=device == "cuda", val=True, **augment_kwargs,
    )
    trainer = model.trainer
    best = Path(trainer.best) if Path(trainer.best).is_file() else Path(trainer.last)
    dest = cfg.model_path(key)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, dest)
    results_csv = Path(trainer.save_dir) / "results.csv"
    info = {"task": task, "weights": dest, "run_dir": Path(trainer.save_dir), "device": device,
            "results_csv": results_csv if results_csv.is_file() else None}
    log.info("Poids %s sauvegardés → %s", key, dest)
    return info

def validate_yolo(weights: str | Path, cfg: Config, split: str = "test", device: str = "cpu",
                  conf: float = 0.001) -> dict[str, Any]:
    """Validation officielle ultralytics sur un split (CPU par défaut)."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    m = model.val(data=str(cfg.data_yaml), split=split, imgsz=cfg.yolo_imgsz, batch=max(1, cfg.yolo_batch // 2),
                  device=device, conf=conf, iou=cfg.nms_iou, plots=False, verbose=False,
                  project=str(cfg.runs_dir.resolve()), name=f"val_{Path(weights).stem}", exist_ok=True)
    out: dict[str, Any] = {}
    blocks = [("box", m.box)] + ([("mask", m.seg)] if getattr(m, "seg", None) is not None and model.task == "segment" else [])
    rows = []
    for prefix, b in blocks:
        out[f"{prefix}_map50"] = float(b.map50)
        out[f"{prefix}_map50_95"] = float(b.map)
        out[f"{prefix}_precision"] = float(b.mp)
        out[f"{prefix}_recall"] = float(b.mr)
        for j, c in enumerate(getattr(b, "ap_class_index", [])):
            rows.append({"metric_type": prefix, "class": CLASS_NAMES[int(c)], "ap50": float(b.ap50[j]),
                         "ap50_95": float(b.ap[j]), "precision": float(b.p[j]), "recall": float(b.r[j])})
    out["per_class"] = pd.DataFrame(rows)
    out["speed_ms"] = dict(getattr(m, "speed", {}))
    return out


def read_results_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def export_onnx(weights: str | Path, imgsz: int = 640) -> Path:
    """Export ONNX optionnel (déploiement léger CPU / edge)."""
    from ultralytics import YOLO

    return Path(YOLO(str(weights)).export(format="onnx", imgsz=imgsz, device="cpu"))


def save_yolo_summary(info: dict, path: Path) -> None:
    save_json({k: (str(v) if isinstance(v, Path) else v) for k, v in info.items()}, path)
