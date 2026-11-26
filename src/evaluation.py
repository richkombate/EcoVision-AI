"""Phase 3 (TDSP) — Évaluation multi-tests et comparaison des modèles (exécutée sur CPU).

Usage CLI (après l'entraînement) ::

    python -m src.evaluate --mode quick
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from .config import CLASS_NAMES, MODEL_DISPLAY_NAMES, NUM_CLASSES, Config
from .metrics import (IOU_THRESHOLDS, detection_metrics, error_breakdown, pr_vs_confidence, recall_by_size,
                      segmentation_metrics)
from .structures import Prediction, Sample


def predict_all(predictor, samples: Sequence[Sample], conf: float = 0.001) -> list[Prediction]:
    """Prédictions à seuil bas (courbes P-R complètes) ; filtrage ultérieur au seuil choisi."""
    return [predictor.predict(s.image, conf=conf) for s in samples]


def evaluate_predictions(key: str, preds: Sequence[Prediction], samples: Sequence[Sample], cfg: Config) -> dict[str, Any]:
    det = detection_metrics(preds, samples, NUM_CLASSES, cfg.conf_threshold)
    det_ag = detection_metrics(preds, samples, NUM_CLASSES, cfg.conf_threshold, class_agnostic=True)
    seg = segmentation_metrics(preds, samples, NUM_CLASSES)
    lat = np.array([p.inference_ms for p in preds]) if preds else np.array([np.nan])
    return {
        "model": key, "nom": MODEL_DISPLAY_NAMES.get(key, key), "n_images": len(samples),
        "map50": det["map50"], "map50_95": det["map50_95"], "precision": det["precision"],
        "recall": det["recall"], "f1": det["f1"], "map50_agnostic": det_ag["map50"],
        "map50_95_agnostic": det_ag["map50_95"], "fg_iou": seg["fg_iou"], "fg_dice": seg["fg_dice"],
        "miou": seg["miou"], "latency_ms": float(np.nanmean(lat)), "latency_p95_ms": float(np.nanpercentile(lat, 95)),
        "_det": det, "_seg": seg,
    }


def compare_models(predictors: dict, samples: Sequence[Sample], cfg: Config,
                   verbose: bool = True) -> tuple[pd.DataFrame, dict[str, list[Prediction]], dict[str, dict]]:
    """Évalue chaque modèle sur les mêmes images → tableau comparatif + cache des prédictions."""
    cache, details, rows = {}, {}, []
    for key, predictor in predictors.items():
        cache[key] = predict_all(predictor, samples)
        res = evaluate_predictions(key, cache[key], samples, cfg)
        details[key] = {"det": res.pop("_det"), "seg": res.pop("_seg")}
        rows.append(res)
        if verbose:
            print(f"✓ {MODEL_DISPLAY_NAMES.get(key, key):<42} mAP50={res['map50']:.3f}  F1={res['f1']:.3f}  "
                  f"IoU={res['fg_iou'] if not np.isnan(res['fg_iou']) else float('nan'):.3f}  {res['latency_ms']:.0f} ms/img")
    return pd.DataFrame(rows), cache, details


def per_class_table(details: dict[str, dict], samples: Sequence[Sample]) -> pd.DataFrame:
    n_gt = np.bincount(np.concatenate([s.classes for s in samples]) if samples else np.zeros(0, int),
                       minlength=NUM_CLASSES)
    rows = []
    for key, d in details.items():
        for c, name in enumerate(CLASS_NAMES):
            rows.append({"model": key, "class": name, "n_gt": int(n_gt[c]), "ap50": d["det"]["ap50_per_class"][c],
                         "ap50_95": d["det"]["ap50_95_per_class"][c], "iou": d["seg"]["class_iou"][c]})
    return pd.DataFrame(rows)


def threshold_sensitivity(cache: dict[str, list[Prediction]], samples: Sequence[Sample]) -> pd.DataFrame:
    return pd.concat([pr_vs_confidence(p, samples).assign(model=k) for k, p in cache.items()], ignore_index=True)


def iou_sensitivity(details: dict[str, dict]) -> pd.DataFrame:
    rows = [{"model": k, "iou_threshold": t, "map": m}
            for k, d in details.items() for t, m in zip(d["det"]["iou_thresholds"], d["det"]["map_per_iou"])]
    return pd.DataFrame(rows)


def size_analysis(cache: dict[str, list[Prediction]], samples: Sequence[Sample], conf: float) -> pd.DataFrame:
    return pd.concat([recall_by_size(p, samples, conf).assign(model=k) for k, p in cache.items()], ignore_index=True)


def error_analysis(cache: dict[str, list[Prediction]], samples: Sequence[Sample], conf: float):
    per_img = {k: error_breakdown(p, samples, conf) for k, p in cache.items()}
    cols = ["tp", "fp_background", "fp_localization", "fp_classification", "fp_duplicate", "fn", "fp"]
    totals = pd.DataFrame([{"model": k, **d[cols].sum().to_dict()} for k, d in per_img.items()])
    return totals, per_img


def best_model(comparison: pd.DataFrame, metric: str = "map50") -> str:
    d = comparison.dropna(subset=[metric])
    return str(d.sort_values(metric, ascending=False).iloc[0]["model"]) if len(d) else "baseline_opencv"


IOU_GRID = list(IOU_THRESHOLDS)
