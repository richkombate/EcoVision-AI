"""Post-traitement des prédictions : filtrage par confiance, NMS, conversion masque → instances,
résumé par catégorie (utilisé par le notebook et l'application Streamlit)."""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from .config import CLASS_NAMES, CLASS_SHORT_FR
from .structures import Prediction


def filter_by_confidence(pred: Prediction, conf_threshold: float) -> Prediction:
    """Conserve uniquement les détections dont le score est >= ``conf_threshold``."""
    if not 0.0 <= conf_threshold <= 1.0:
        raise ValueError("Le seuil de confiance doit être compris entre 0 et 1.")
    return pred.subset(np.where(pred.scores >= conf_threshold)[0])


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU entre deux ensembles de boîtes xyxy : renvoie une matrice (len(a), len(b))."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(axis=2)
    area_a = np.clip(a[:, 2:] - a[:, :2], 0, None).prod(axis=1)
    area_b = np.clip(b[:, 2:] - b[:, :2], 0, None).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.5,
        classes: np.ndarray | None = None) -> np.ndarray:
    """Non-Maximum Suppression (par classe si ``classes`` est fourni). Renvoie les indices gardés."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(boxes) == 0:
        return np.zeros(0, dtype=np.int64)
    if classes is not None:  # astuce : décalage des boîtes par classe
        offset = (np.asarray(classes, dtype=np.float32) * (boxes.max() + 1.0))[:, None]
        boxes = boxes + offset
    order = np.argsort(-scores)
    keep: list[int] = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        ious = box_iou_matrix(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_threshold]
    return np.array(keep, dtype=np.int64)


def semantic_to_instances(semantic: np.ndarray, min_area: int = 30, model_name: str = "",
                          probs: np.ndarray | None = None) -> Prediction:
    """Transforme un masque sémantique (0 = fond, c+1 = classe c) en instances via les
    composantes connexes. Le score d'une instance = probabilité moyenne de sa classe."""
    sem = semantic.astype(np.uint8)
    h, w = sem.shape
    boxes, scores, classes, masks = [], [], [], []
    for c in np.unique(sem):
        if c == 0:
            continue
        n, labels, stats, _ = cv2.connectedComponentsWithStats((sem == c).astype(np.uint8), connectivity=8)
        for k in range(1, n):
            x, y, bw, bh, area = stats[k]
            if area < min_area:
                continue
            m = labels == k
            score = float(probs[c][m].mean()) if probs is not None else 1.0
            boxes.append([x, y, x + bw, y + bh])
            scores.append(score)
            classes.append(int(c) - 1)
            masks.append(m)
    if not boxes:
        pred = Prediction.empty((h, w), model_name, with_masks=True)
        pred.semantic_mask = sem
        return pred
    return Prediction(np.array(boxes, np.float32), np.array(scores, np.float32), np.array(classes),
                      (h, w), masks=np.stack(masks), semantic_mask=sem, model_name=model_name)


def summarize_prediction(pred: Prediction, class_names: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    """Résumé lisible : comptage par catégorie, score moyen et surface couverte.

    Ne plante jamais, même sans aucune détection (tableau à zéro)."""
    class_names = class_names or CLASS_NAMES
    rows = []
    fg_total = pred.foreground_mask()
    area_img = float(pred.image_shape[0] * pred.image_shape[1]) or 1.0
    for cid, name in enumerate(class_names):
        sel = pred.classes == cid
        n = int(sel.sum())
        surf = np.nan
        if pred.masks is not None and n:
            surf = 100.0 * pred.masks[sel].any(axis=0).sum() / area_img
        elif pred.semantic_mask is not None:
            surf = 100.0 * (pred.semantic_mask == cid + 1).sum() / area_img
        rows.append({
            "classe": name,
            "catégorie": CLASS_SHORT_FR.get(name, name),
            "nombre": n,
            "score_moyen": float(pred.scores[sel].mean()) if n else np.nan,
            "score_max": float(pred.scores[sel].max()) if n else np.nan,
            "surface_%": surf,
        })
    df = pd.DataFrame(rows)
    stats = {
        "n_objets": int(len(pred)),
        "score_moyen": float(pred.scores.mean()) if len(pred) else 0.0,
        "surface_couverte_%": float(100.0 * fg_total.sum() / area_img) if fg_total is not None else None,
        "categorie_dominante": (df.sort_values("nombre", ascending=False).iloc[0]["catégorie"]
                                if len(pred) else None),
        "inference_ms": float(pred.inference_ms),
    }
    return df, stats
