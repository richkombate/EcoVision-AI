"""Inférence unifiée sur CPU : chaque modèle expose ``predict(image_bgr, conf) -> Prediction``.

L'entraînement exploite le GPU (``src.train``) ; ici tout est chargé explicitement sur CPU
(``map_location="cpu"``, ``device="cpu"``) pour l'évaluation, le notebook et Streamlit.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from .baseline_opencv import OpenCVBaseline
from .config import MODEL_DISPLAY_NAMES, MODEL_KEYS, Config
from .postprocessing import semantic_to_instances
from .preprocessing import unletterbox
from .segmentation_torch import image_to_tensor, load_seg_checkpoint
from .structures import Prediction

INFER_DEVICE = "cpu"


class BaselinePredictor:
    key = "baseline_opencv"

    def __init__(self, params_path: Path | None = None):
        self.model = OpenCVBaseline.load(params_path) if params_path else OpenCVBaseline()

    def predict(self, image_bgr: np.ndarray, conf: float = 0.25) -> Prediction:
        pred = self.model.predict(image_bgr, conf=conf)
        pred.model_name = self.key
        return pred


class YoloPredictor:
    """Wrapper ultralytics (détection ou segmentation d'instances), forcé sur CPU."""

    def __init__(self, weights: str | Path, key: str = "yolo_det", imgsz: int = 640, nms_iou: float = 0.6):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.key, self.imgsz, self.nms_iou = key, imgsz, nms_iou
        self.task = self.model.task
        self.predict(np.full((imgsz, imgsz, 3), 114, np.uint8))  # warm-up (fusion des couches)

    def predict(self, image_bgr: np.ndarray, conf: float = 0.25, nms_iou: float | None = None) -> Prediction:
        t0 = time.perf_counter()
        h, w = image_bgr.shape[:2]
        res = self.model.predict(image_bgr, conf=conf, iou=nms_iou or self.nms_iou, imgsz=self.imgsz,
                                 device=INFER_DEVICE, verbose=False, retina_masks=True, max_det=300)[0]
        ms = (time.perf_counter() - t0) * 1000
        b = res.boxes
        if b is None or len(b) == 0:
            pred = Prediction.empty((h, w), self.key, with_masks=self.task == "segment")
            pred.inference_ms = ms
            return pred
        masks = None
        if self.task == "segment" and res.masks is not None:
            masks = res.masks.data.cpu().numpy() > 0.5
            if masks.shape[1:] != (h, w):  # sécurité (retina_masks devrait déjà donner H×W)
                import cv2
                masks = np.stack([cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
                                  for m in masks])
        return Prediction(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int), (h, w),
                          masks=masks, model_name=self.key, inference_ms=ms)


class TorchSegPredictor:
    """Segmentation sémantique PyTorch → masque + instances (composantes connexes)."""

    key = "seg_torch"

    def __init__(self, weights: str | Path, min_component_area: int = 30):
        self.model, self.ckpt = load_seg_checkpoint(weights, INFER_DEVICE)
        self.img_size = int(self.ckpt["img_size"])
        self.min_area = min_component_area
        self.predict(np.full((self.img_size, self.img_size, 3), 114, np.uint8))  # warm-up

    @torch.inference_mode()
    def predict_probs(self, image_bgr: np.ndarray) -> np.ndarray:
        x, meta = image_to_tensor(image_bgr, self.img_size)
        probs = self.model(x).softmax(1)[0].permute(1, 2, 0).numpy()  # (S, S, C)
        import cv2
        return unletterbox(probs, meta, interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1)  # (C, H, W)

    def predict(self, image_bgr: np.ndarray, conf: float = 0.25) -> Prediction:
        t0 = time.perf_counter()
        probs = self.predict_probs(image_bgr)
        sem = probs.argmax(0).astype(np.uint8)
        pred = semantic_to_instances(sem, self.min_area, self.key, probs=probs)
        pred = pred.subset(np.where(pred.scores >= conf)[0])
        pred.inference_ms = (time.perf_counter() - t0) * 1000
        return pred


def available_models(cfg: Config) -> dict[str, Path | None]:
    """Modèles utilisables : la baseline est toujours disponible, les autres si leurs poids existent."""
    out: dict[str, Path | None] = {"baseline_opencv": cfg.model_path("baseline_opencv")}
    for key in MODEL_KEYS[1:]:
        p = cfg.model_path(key)
        if p.is_file():
            out[key] = p
    return out


def load_predictor(key: str, cfg: Config):
    path = cfg.model_path(key)
    if key == "baseline_opencv":
        return BaselinePredictor(path if path.is_file() else None)
    if not path.is_file():
        raise FileNotFoundError(f"Poids introuvables pour {MODEL_DISPLAY_NAMES.get(key, key)} : {path}")
    if key in ("yolo_det", "yolo_seg"):
        return YoloPredictor(path, key, cfg.yolo_imgsz, cfg.nms_iou)
    if key == "seg_torch":
        return TorchSegPredictor(path, cfg.min_component_area)
    raise KeyError(key)


def load_all_predictors(cfg: Config, verbose: bool = True) -> dict:
    preds = {}
    for key in available_models(cfg):
        try:
            preds[key] = load_predictor(key, cfg)
        except Exception as exc:  # noqa: BLE001
            if verbose:
                print(f"[!] {key} non chargé : {exc}")
    if verbose:
        print("Modèles chargés (CPU) :", ", ".join(MODEL_DISPLAY_NAMES[k] for k in preds))
    return preds
