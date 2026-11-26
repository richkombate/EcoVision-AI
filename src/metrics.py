"""Métriques de détection et de segmentation (implémentation NumPy indépendante).

Elles s'appliquent à TOUS les modèles (y compris la baseline OpenCV et le U-Net), ce qui
garantit une comparaison équitable. Pour YOLO, les métriques officielles ultralytics
(``model.val``) sont aussi calculées dans le notebook à titre de contrôle croisé.

* Détection : Précision, Rappel, F1 (au seuil de confiance), AP/mAP@0.5 et mAP@0.5:0.95
  (interpolation COCO 101 points, appariement glouton par score décroissant).
* Segmentation : IoU, Dice (masque binaire déchet/fond), IoU par classe, mIoU.
"""
from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import pandas as pd

from .config import SIZE_THRESHOLDS
from .postprocessing import box_iou_matrix
from .structures import Prediction, Sample

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)


# --------------------------------------------------------------------------- #
# Segmentation
# --------------------------------------------------------------------------- #
def mask_iou(pred: np.ndarray, gt: np.ndarray, empty_value: float = 1.0) -> float:
    """IoU = |A∩B| / |A∪B|. Deux masques vides → ``empty_value`` (1.0 par convention)."""
    pred, gt = np.asarray(pred).astype(bool), np.asarray(gt).astype(bool)
    if pred.shape != gt.shape:
        raise ValueError(f"Formes différentes : {pred.shape} vs {gt.shape}")
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return float(empty_value)
    return float(np.logical_and(pred, gt).sum() / union)


def dice_score(pred: np.ndarray, gt: np.ndarray, empty_value: float = 1.0) -> float:
    """Dice = 2|A∩B| / (|A| + |B|). Deux masques vides → ``empty_value``."""
    pred, gt = np.asarray(pred).astype(bool), np.asarray(gt).astype(bool)
    if pred.shape != gt.shape:
        raise ValueError(f"Formes différentes : {pred.shape} vs {gt.shape}")
    denom = pred.sum() + gt.sum()
    if denom == 0:
        return float(empty_value)
    return float(2.0 * np.logical_and(pred, gt).sum() / denom)


def pixel_confusion(pred_sem: np.ndarray, gt_sem: np.ndarray, n_labels: int) -> np.ndarray:
    """Matrice de confusion pixel (lignes = vérité, colonnes = prédiction)."""
    gt = gt_sem.reshape(-1).astype(np.int64)
    pr = np.clip(pred_sem.reshape(-1).astype(np.int64), 0, n_labels - 1)
    return np.bincount(gt * n_labels + pr, minlength=n_labels**2).reshape(n_labels, n_labels)


def iou_from_confusion(cm: np.ndarray) -> np.ndarray:
    inter = np.diag(cm).astype(np.float64)
    union = cm.sum(0) + cm.sum(1) - np.diag(cm)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, np.nan)


def segmentation_metrics(preds: Sequence[Prediction], samples: Sequence[Sample], num_classes: int) -> dict:
    """IoU / Dice binaires (cumulés sur le jeu) + IoU par classe si un masque sémantique existe."""
    inter = union = psum = gsum = 0
    per_img_iou: list[float] = []
    cm = np.zeros((num_classes + 1, num_classes + 1), dtype=np.int64)
    has_sem = True
    for pred, s in zip(preds, samples):
        fg = pred.foreground_mask()
        if fg is None:
            return {"fg_iou": np.nan, "fg_dice": np.nan, "fg_iou_img_mean": np.nan, "miou": np.nan,
                    "class_iou": [np.nan] * num_classes, "pixel_acc": np.nan}
        gt_sem = s.semantic_mask()
        gt = gt_sem > 0
        i, u = np.logical_and(fg, gt).sum(), np.logical_or(fg, gt).sum()
        inter, union, psum, gsum = inter + i, union + u, psum + fg.sum(), gsum + gt.sum()
        per_img_iou.append(mask_iou(fg, gt))
        sem = pred.to_semantic()
        if sem is None:
            has_sem = False
        else:
            cm += pixel_confusion(sem, gt_sem, num_classes + 1)
    out = {
        "fg_iou": float(inter / union) if union else 1.0,
        "fg_dice": float(2 * inter / (psum + gsum)) if (psum + gsum) else 1.0,
        "fg_iou_img_mean": float(np.mean(per_img_iou)) if per_img_iou else np.nan,
    }
    if has_sem and cm.sum():
        ious = iou_from_confusion(cm)
        out["class_iou"] = ious[1:].tolist()
        out["miou"] = float(np.nanmean(ious[1:])) if np.isfinite(ious[1:]).any() else np.nan
        out["pixel_acc"] = float(np.diag(cm).sum() / cm.sum())
        out["confusion"] = cm
    else:
        out.update({"class_iou": [np.nan] * num_classes, "miou": np.nan, "pixel_acc": np.nan})
    return out


# --------------------------------------------------------------------------- #
# Détection
# --------------------------------------------------------------------------- #
def match_image(pred_boxes: np.ndarray, pred_scores: np.ndarray, pred_cls: np.ndarray,
                gt_boxes: np.ndarray, gt_cls: np.ndarray, iou_thresholds: Sequence[float] = (0.5,),
                class_aware: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Appariement glouton (score décroissant) de type COCO.

    Renvoie ``tp`` (P, T) et ``gt_matched`` (G, T) pour chaque seuil IoU (ordre d'origine)."""
    P, G, T = len(pred_scores), len(gt_boxes), len(iou_thresholds)
    tp = np.zeros((P, T), dtype=bool)
    gt_matched = np.zeros((G, T), dtype=bool)
    if P == 0 or G == 0:
        return tp, gt_matched
    order = np.argsort(-np.asarray(pred_scores), kind="stable")
    ious = box_iou_matrix(pred_boxes[order], gt_boxes)
    if class_aware:
        ious = np.where(pred_cls[order][:, None] == gt_cls[None, :], ious, -1.0)
    for t, thr in enumerate(iou_thresholds):
        matched = np.zeros(G, dtype=bool)
        for r in range(P):
            cand = np.where(matched, -1.0, ious[r])
            j = int(np.argmax(cand))
            if cand[j] >= thr:
                matched[j] = True
                tp[order[r], t] = True
        gt_matched[:, t] = matched
    return tp, gt_matched


def average_precision(tp_sorted: np.ndarray, n_gt: int) -> float:
    """AP par interpolation COCO 101 points à partir des TP triés par score décroissant."""
    if n_gt == 0:
        return np.nan
    if len(tp_sorted) == 0:
        return 0.0
    tpc = np.cumsum(tp_sorted)
    fpc = np.cumsum(~tp_sorted)
    recall = tpc / n_gt
    precision = tpc / np.maximum(tpc + fpc, 1e-12)
    precision = np.maximum.accumulate(precision[::-1])[::-1]  # enveloppe décroissante
    rec_points = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, rec_points, side="left")
    q = np.where(idx < len(precision), precision[np.minimum(idx, len(precision) - 1)], 0.0)
    return float(q.mean())


def _prepare(preds: Sequence[Prediction], samples: Sequence[Sample], class_agnostic: bool,
             iou_thresholds: Sequence[float]):
    all_tp, all_scores, all_cls, gt_cls_list = [], [], [], []
    per_image = []
    for pred, s in zip(preds, samples):
        gcls = np.zeros(len(s.classes), np.int64) if class_agnostic else s.classes.astype(np.int64)
        pcls = np.zeros(len(pred), np.int64) if class_agnostic else pred.classes
        tp, gm = match_image(pred.boxes, pred.scores, pcls, s.boxes, gcls, iou_thresholds, True)
        all_tp.append(tp)
        all_scores.append(pred.scores)
        all_cls.append(pcls)
        gt_cls_list.append(gcls)
        per_image.append((tp, gm, pred.scores))
    T = len(iou_thresholds)
    tp = np.concatenate(all_tp) if all_tp else np.zeros((0, T), bool)
    scores = np.concatenate(all_scores) if all_scores else np.zeros(0)
    pcls = np.concatenate(all_cls) if all_cls else np.zeros(0, np.int64)
    gcls = np.concatenate(gt_cls_list) if gt_cls_list else np.zeros(0, np.int64)
    return tp, scores, pcls, gcls, per_image


def detection_metrics(preds: Sequence[Prediction], samples: Sequence[Sample], num_classes: int,
                      conf_threshold: float = 0.25, class_agnostic: bool = False,
                      iou_thresholds: Sequence[float] = IOU_THRESHOLDS) -> dict:
    """mAP@0.5, mAP@0.5:0.95, AP par classe et P/R/F1 (IoU 0.5, au seuil ``conf_threshold``).

    Les prédictions doivent être produites avec un seuil de confiance bas (ex. 0.001) pour
    que la courbe précision-rappel soit complète ; P/R/F1 sont ensuite calculés au seuil choisi."""
    iou_thresholds = list(iou_thresholds)
    nc = 1 if class_agnostic else num_classes
    tp, scores, pcls, gcls, _ = _prepare(preds, samples, class_agnostic, iou_thresholds)
    order = np.argsort(-scores, kind="stable")
    tp, scores, pcls = tp[order], scores[order], pcls[order]
    ap = np.full((nc, len(iou_thresholds)), np.nan)
    for c in range(nc):
        n_gt = int((gcls == c).sum())
        sel = pcls == c
        for t in range(len(iou_thresholds)):
            ap[c, t] = average_precision(tp[sel, t], n_gt)
    keep = scores >= conf_threshold
    tp50 = int(tp[keep, 0].sum()) if len(tp) else 0
    fp50 = int(keep.sum()) - tp50
    fn50 = int(len(gcls)) - tp50
    precision = tp50 / max(tp50 + fp50, 1) if (tp50 + fp50) else 0.0
    recall = tp50 / max(len(gcls), 1) if len(gcls) else np.nan
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # classes absentes (NaN) ignorées
        map_per_iou = np.nanmean(ap, axis=0) if np.isfinite(ap).any() else np.full(len(iou_thresholds), np.nan)
        ap_cls = np.nanmean(ap, axis=1) if np.isfinite(ap).any() else np.full(nc, np.nan)
        map_all = float(np.nanmean(map_per_iou)) if np.isfinite(map_per_iou).any() else np.nan
    return {
        "map50": float(map_per_iou[0]),
        "map50_95": map_all,
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "tp": tp50, "fp": fp50, "fn": fn50,
        "ap50_per_class": ap[:, 0].tolist(),
        "ap50_95_per_class": ap_cls.tolist(),
        "map_per_iou": map_per_iou.tolist(),
        "iou_thresholds": iou_thresholds,
    }


def pr_vs_confidence(preds: Sequence[Prediction], samples: Sequence[Sample],
                     thresholds: Sequence[float] = tuple(np.round(np.arange(0.05, 0.96, 0.05), 2)),
                     iou_threshold: float = 0.5, class_agnostic: bool = False) -> pd.DataFrame:
    """Sensibilité au seuil de confiance : Précision / Rappel / F1 pour chaque seuil."""
    tp, scores, _, gcls, _ = _prepare(preds, samples, class_agnostic, [iou_threshold])
    n_gt = len(gcls)
    rows = []
    for thr in thresholds:
        keep = scores >= thr
        t = int(tp[keep, 0].sum()) if len(tp) else 0
        n = int(keep.sum())
        p = t / n if n else 0.0
        r = t / n_gt if n_gt else np.nan
        rows.append({"conf_threshold": float(thr), "precision": p, "recall": r,
                     "f1": 2 * p * r / (p + r) if (p + r) else 0.0, "n_pred": n})
    return pd.DataFrame(rows)


def size_bucket(rel_area: float) -> str:
    small, medium = SIZE_THRESHOLDS
    return "small" if rel_area < small else ("medium" if rel_area < medium else "large")


def recall_by_size(preds: Sequence[Prediction], samples: Sequence[Sample], conf_threshold: float = 0.25,
                   iou_threshold: float = 0.5, class_agnostic: bool = True) -> pd.DataFrame:
    """Rappel par taille d'objet (small / medium / large, seuils équivalents COCO)."""
    rows = []
    for pred, s in zip(preds, samples):
        p = pred.subset(np.where(pred.scores >= conf_threshold)[0])
        gcls = np.zeros(len(s.classes), np.int64) if class_agnostic else s.classes
        pcls = np.zeros(len(p), np.int64) if class_agnostic else p.classes
        _, gm = match_image(p.boxes, p.scores, pcls, s.boxes, gcls, [iou_threshold])
        img_area = float(s.shape[0] * s.shape[1])
        for k, a in enumerate(s.areas):
            rows.append({"size": size_bucket(a / img_area), "class_id": int(s.classes[k]), "detected": bool(gm[k, 0])})
    df = pd.DataFrame(rows, columns=["size", "class_id", "detected"])
    if df.empty:
        return pd.DataFrame(columns=["size", "n_gt", "recall"])
    out = df.groupby("size")["detected"].agg(n_gt="size", recall="mean").reset_index()
    out["size"] = pd.Categorical(out["size"], ["small", "medium", "large"], ordered=True)
    return out.sort_values("size").reset_index(drop=True)


def error_breakdown(preds: Sequence[Prediction], samples: Sequence[Sample], conf_threshold: float = 0.25,
                    iou_threshold: float = 0.5) -> pd.DataFrame:
    """Analyse des erreurs par image : TP, FP (fond / localisation / classe / doublon), FN."""
    rows = []
    for pred, s in zip(preds, samples):
        p = pred.subset(np.where(pred.scores >= conf_threshold)[0])
        gb, gc = s.boxes, s.classes
        tp, gm = match_image(p.boxes, p.scores, p.classes, gb, gc, [iou_threshold], True)
        ious = box_iou_matrix(p.boxes, gb)
        counts = {"tp": int(tp.sum()), "fp_background": 0, "fp_localization": 0,
                  "fp_classification": 0, "fp_duplicate": 0, "fn": int((~gm[:, 0]).sum()) if len(gb) else 0}
        for i in np.where(~tp[:, 0])[0]:
            if ious.shape[1] == 0 or ious[i].max() < 0.1:
                counts["fp_background"] += 1
                continue
            same = gc == p.classes[i]
            if (same & (ious[i] >= iou_threshold)).any():
                counts["fp_duplicate"] += 1
            elif ((~same) & (ious[i] >= iou_threshold)).any():
                counts["fp_classification"] += 1
            else:
                counts["fp_localization"] += 1
        counts["fp"] = sum(v for k, v in counts.items() if k.startswith("fp_"))
        rows.append({"image_id": s.image_id, "n_gt": len(gb), **counts})
    return pd.DataFrame(rows)
