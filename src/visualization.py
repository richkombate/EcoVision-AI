"""Visualisations : annotations (boîtes / masques), comparaisons de modèles, robustesse, courbes."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import CLASS_COLORS_RGB, CLASS_NAMES, CLASS_SHORT_FR
from .structures import Prediction, Sample
from .utils import bgr2rgb

MODEL_COLORS = {"baseline_opencv": "#8C8C8C", "yolo_det": "#0072B2", "yolo_seg": "#009E73", "seg_torch": "#D55E00"}
SHORT_MODEL = {"baseline_opencv": "Baseline OpenCV", "yolo_det": "YOLO det", "yolo_seg": "YOLO-seg",
               "seg_torch": "Seg. PyTorch"}

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 100, "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False})


def save_fig(fig: plt.Figure, path: str | Path | None, dpi: int = 130) -> None:
    if path is None:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")


def _color(cid: int) -> tuple[int, int, int]:
    return CLASS_COLORS_RGB[CLASS_NAMES[int(cid) % len(CLASS_NAMES)]]


def _overlay_mask(img: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> None:
    if mask is None or not mask.any():
        return
    img[mask] = (1 - alpha) * img[mask] + alpha * np.array(color, np.float32)


def _draw_label(img: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int], scale: float) -> None:
    (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    y = max(th + 4, y)
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y), color, -1)
    cv2.putText(img, text, (x + 2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_prediction(image_bgr: np.ndarray, pred: Prediction, show_boxes: bool = True, show_masks: bool = True,
                    show_labels: bool = True, alpha: float = 0.45) -> np.ndarray:
    """Image RGB annotée (masques semi-transparents + boîtes + étiquettes classe/score)."""
    img = bgr2rgb(image_bgr).astype(np.float32)
    h, w = img.shape[:2]
    thick = max(2, int(round(max(h, w) / 400)))
    scale = max(0.4, max(h, w) / 1400)
    if show_masks:
        if pred.masks is not None:
            for i in np.argsort(pred.scores):
                _overlay_mask(img, pred.masks[i], _color(pred.classes[i]), alpha)
        elif pred.semantic_mask is not None:
            for c in range(len(CLASS_NAMES)):
                _overlay_mask(img, pred.semantic_mask == c + 1, _color(c), alpha)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if show_boxes or show_labels:
        for (x0, y0, x1, y1), s, c in zip(pred.boxes.astype(int), pred.scores, pred.classes):
            col = _color(c)
            if show_boxes:
                cv2.rectangle(img, (x0, y0), (x1, y1), col, thick)
            if show_labels:
                _draw_label(img, f"{CLASS_SHORT_FR[CLASS_NAMES[c]]} {s:.2f}", x0, y0, col, scale)
    return img


def draw_ground_truth(sample: Sample, show_boxes: bool = True, show_masks: bool = True,
                      show_labels: bool = True, alpha: float = 0.45) -> np.ndarray:
    gt = Prediction(sample.boxes, np.ones(len(sample.classes)), sample.classes, sample.shape,
                    masks=sample.instance_masks(), model_name="GT")
    img = draw_prediction(sample.image, gt, show_boxes, show_masks, False, alpha)
    if show_labels:
        h, w = sample.shape
        scale = max(0.4, max(h, w) / 1400)
        for (x0, y0, _, _), c in zip(sample.boxes.astype(int), sample.classes):
            _draw_label(img, CLASS_SHORT_FR[CLASS_NAMES[c]], x0, y0, _color(c), scale)
    return img


def class_legend_handles():
    from matplotlib.patches import Patch
    return [Patch(color=np.array(CLASS_COLORS_RGB[n]) / 255, label=CLASS_SHORT_FR[n]) for n in CLASS_NAMES]


def show_grid(images: Sequence[np.ndarray], titles: Sequence[str] | None = None, ncols: int = 4,
              cell: float = 3.6, suptitle: str | None = None, legend: bool = False) -> plt.Figure:
    n = len(images)
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols)) or 1
    fig, axes = plt.subplots(nrows, ncols, figsize=(cell * ncols, cell * nrows * 0.8), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, im in enumerate(images):
        ax = axes.ravel()[k]
        ax.imshow(im)
        if titles:
            ax.set_title(titles[k], fontsize=9)
    if suptitle:
        fig.suptitle(suptitle, fontsize=13, fontweight="bold")
    if legend:
        fig.legend(handles=class_legend_handles(), loc="lower center", ncol=len(CLASS_NAMES), frameon=False,
                   bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, 0.06, 1, 1))
    else:
        fig.tight_layout()
    return fig


def plot_gt_vs_pred(samples: Sequence[Sample], preds_by_model: dict[str, list[Prediction]], idx: Sequence[int],
                    conf: float = 0.25, cell: float = 3.2) -> plt.Figure:
    """Grille « Vérité terrain vs prédictions » : une ligne par image, une colonne par modèle."""
    keys = list(preds_by_model)
    fig, axes = plt.subplots(len(idx), len(keys) + 1, figsize=(cell * (len(keys) + 1), cell * 0.8 * len(idx)),
                             squeeze=False)
    for r, i in enumerate(idx):
        axes[r, 0].imshow(draw_ground_truth(samples[i], show_labels=False))
        axes[r, 0].set_title(f"Vérité terrain ({len(samples[i].classes)})" if r == 0 else f"GT ({len(samples[i].classes)})", fontsize=9)
        for c, k in enumerate(keys, 1):
            p = preds_by_model[k][i]
            p = p.subset(np.where(p.scores >= conf)[0])
            axes[r, c].imshow(draw_prediction(samples[i].image, p, show_labels=False))
            axes[r, c].set_title(f"{SHORT_MODEL.get(k, k)} ({len(p)})", fontsize=9)
    for ax in axes.ravel():
        ax.axis("off")
    fig.legend(handles=class_legend_handles(), loc="lower center", ncol=len(CLASS_NAMES), frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.25 / max(len(idx), 1), 1, 1))
    return fig


def plot_model_comparison(df: pd.DataFrame, metrics: Sequence[str] = ("map50", "map50_95", "precision", "recall",
                                                                        "f1", "fg_iou", "fg_dice")) -> plt.Figure:
    metrics = [m for m in metrics if m in df]
    long = df.melt(id_vars="model", value_vars=metrics, var_name="métrique", value_name="valeur")
    long["modèle"] = long.model.map(SHORT_MODEL)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    sns.barplot(data=long, x="métrique", y="valeur", hue="modèle", ax=ax,
                palette=[MODEL_COLORS[k] for k in df.model], hue_order=[SHORT_MODEL[k] for k in df.model])
    ax.set_ylim(0, 1.1)
    ax.set_title("Comparaison des modèles sur le jeu de test")
    ax.set_xlabel("")
    ax.legend(title="", ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=9, frameon=False)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.2f", fontsize=7, padding=1)
    fig.tight_layout()
    return fig


def plot_per_class_heatmap(df: pd.DataFrame, value: str = "ap50", title: str = "AP@0.5 par classe") -> plt.Figure:
    pv = df.pivot_table(index="model", columns="class", values=value)
    pv = pv.reindex(columns=[c for c in CLASS_NAMES if c in pv.columns])
    pv.index = [SHORT_MODEL.get(i, i) for i in pv.index]
    pv.columns = [CLASS_SHORT_FR[c] for c in pv.columns]
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(pv) + 1.8))
    sns.heatmap(pv, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1, ax=ax, cbar_kws={"label": value})
    ax.set_title(title)
    ax.set_ylabel("")
    fig.tight_layout()
    return fig


def plot_threshold_sensitivity(df: pd.DataFrame) -> plt.Figure:
    models = list(dict.fromkeys(df.model))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, m in zip(axes, ("precision", "recall", "f1")):
        for k in models:
            d = df[df.model == k]
            ax.plot(d.conf_threshold, d[m], marker="o", ms=3, label=SHORT_MODEL.get(k, k), color=MODEL_COLORS.get(k))
        ax.set_title({"precision": "Précision", "recall": "Rappel", "f1": "F1"}[m] + " vs seuil de confiance")
        ax.set_xlabel("seuil de confiance")
        ax.set_ylim(0, 1.02)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_iou_sensitivity(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 4))
    for k in dict.fromkeys(df.model):
        d = df[df.model == k]
        ax.plot(d.iou_threshold, d["map"], marker="o", label=SHORT_MODEL.get(k, k), color=MODEL_COLORS.get(k))
    ax.set(xlabel="seuil IoU d'appariement", ylabel="mAP", title="Sensibilité au seuil IoU", ylim=(0, 1.02))
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_size_recall(df: pd.DataFrame) -> plt.Figure:
    d = df.copy()
    d["modèle"] = d.model.map(SHORT_MODEL)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=d, x="size", y="recall", hue="modèle", order=["small", "medium", "large"], ax=ax,
                palette=[MODEL_COLORS[k] for k in dict.fromkeys(d.model)])
    ax.set(ylim=(0, 1.05), xlabel="taille d'objet (seuils COCO relatifs)", ylabel="rappel @IoU0.5",
           title="Rappel par taille d'objet")
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.2f", fontsize=7)
    fig.tight_layout()
    return fig


def plot_error_breakdown(df: pd.DataFrame) -> plt.Figure:
    cols = ["tp", "fp_background", "fp_localization", "fp_classification", "fp_duplicate", "fn"]
    labels = ["Vrais positifs", "FP fond", "FP localisation", "FP classe", "FP doublon", "Objets manqués (FN)"]
    d = df.set_index("model")[cols]
    d.index = [SHORT_MODEL.get(i, i) for i in d.index]
    d.columns = labels
    fig, ax = plt.subplots(figsize=(10, 0.7 * len(d) + 1.8))
    d.plot.barh(stacked=True, ax=ax, color=["#009E73", "#E69F00", "#F0E442", "#CC79A7", "#999999", "#D55E00"])
    ax.set_title("Analyse des erreurs (IoU 0.5, seuil de confiance)")
    ax.legend(fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.45))
    fig.tight_layout()
    return fig


def plot_robustness_heatmap(summary: pd.DataFrame, value: str = "retention",
                            title: str = "Rétention de performance sous perturbation (mAP@0.5 agnostique)") -> plt.Figure:
    d = summary.copy()
    d["condition"] = d.label + " – " + d.severity
    pv = d.pivot_table(index="model", columns="condition", values=value, sort=False)
    pv.index = [SHORT_MODEL.get(i, i) for i in pv.index]
    fig, ax = plt.subplots(figsize=(max(10, 0.75 * pv.shape[1]), 0.7 * len(pv) + 2.5))
    sns.heatmap(pv, annot=True, fmt=".2f", cmap="RdYlGn", vmin=0, vmax=1.1, ax=ax, cbar_kws={"label": value})
    ax.set_title(title)
    ax.set_ylabel("")
    ax.set_xlabel("")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", fontsize=8)
    fig.tight_layout()
    return fig


def plot_robustness_by_category(df: pd.DataFrame, metric: str = "map50_agnostic") -> plt.Figure:
    d = df.copy()
    d["modèle"] = d.model.map(SHORT_MODEL)
    agg = d.groupby(["category", "modèle"], sort=False)[metric].mean().reset_index()
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.barplot(data=agg, x="category", y=metric, hue="modèle", ax=ax,
                palette=[MODEL_COLORS[k] for k in dict.fromkeys(d.model)])
    ax.set(xlabel="", ylabel=metric, title="Performance moyenne par famille de conditions visuelles")
    fig.tight_layout()
    return fig


def plot_yolo_history(df: pd.DataFrame, title: str = "Courbes d'entraînement YOLO") -> plt.Figure:
    cols = df.columns
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for c in [c for c in cols if c.startswith("train/")]:
        axes[0].plot(df.epoch, df[c], label=c.replace("train/", ""))
    for c in [c for c in cols if c.startswith("val/")]:
        axes[1].plot(df.epoch, df[c], label=c.replace("val/", ""))
    for c in [c for c in cols if c.startswith("metrics/")]:
        axes[2].plot(df.epoch, df[c], label=c.replace("metrics/", ""))
    for ax, t in zip(axes, ("Pertes entraînement", "Pertes validation", "Métriques validation")):
        ax.set_title(t)
        ax.set_xlabel("epoch")
        ax.legend(fontsize=7)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_seg_history(hist: pd.DataFrame, title: str = "Courbes d'entraînement — segmentation PyTorch") -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    axes[0].plot(hist.epoch, hist.train_loss, label="train")
    axes[0].plot(hist.epoch, hist.val_loss, label="val")
    axes[0].set_title("Perte (CE + Dice)")
    for c in ("val_miou", "val_fg_iou", "val_pixel_acc"):
        axes[1].plot(hist.epoch, hist[c], label=c)
    axes[1].set_title("Métriques de validation")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.legend(fontsize=8)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_confusion(cm: np.ndarray, labels: Sequence[str], title: str = "Matrice de confusion (pixels)",
                   normalize: bool = True) -> plt.Figure:
    m = cm.astype(np.float64)
    if normalize:
        m = m / np.maximum(m.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(m, annot=True, fmt=".2f" if normalize else "d", cmap="Blues", xticklabels=labels,
                yticklabels=labels, ax=ax)
    ax.set(xlabel="prédiction", ylabel="vérité terrain", title=title)
    fig.tight_layout()
    return fig
