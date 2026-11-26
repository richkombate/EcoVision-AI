"""Tests de robustesse — conditions visuelles dégradées (point clé du projet).

Chaque perturbation s'applique à un ``Sample`` : l'image est dégradée et la vérité terrain
transformée de façon cohérente (ex. rotation des polygones). Catégories :

* Éclairage : faible lumière / ombre (gamma + gain), surexposition ;
* Netteté & bruit : flou gaussien (défocalisation), flou de mouvement, bruit capteur ;
* Géométrie & échelle : perte de résolution (réduction puis agrandissement), rotation ;
* Occlusion : masquage partiel de chaque objet (recadrage / obstruction simulés).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import cv2
import numpy as np
import pandas as pd

from .config import NUM_CLASSES
from .metrics import detection_metrics, segmentation_metrics
from .structures import Prediction, Sample


# --------------------------------------------------------------------------- #
# Perturbations élémentaires (image seule)
# --------------------------------------------------------------------------- #
def low_light(image: np.ndarray, factor: float) -> np.ndarray:
    """Assombrissement réaliste : gamma > 1 puis gain < 1."""
    x = image.astype(np.float32) / 255.0
    x = np.power(x, 1.0 + (1.0 - factor)) * factor
    return np.clip(x * 255, 0, 255).astype(np.uint8)


def overexpose(image: np.ndarray, factor: float) -> np.ndarray:
    return np.clip(image.astype(np.float32) * factor + 20 * (factor - 1), 0, 255).astype(np.uint8)


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)


def motion_blur(image: np.ndarray, length: int, angle: float = 0.0) -> np.ndarray:
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    k = cv2.warpAffine(k, M, (length, length))
    return cv2.filter2D(image, -1, k / max(k.sum(), 1e-6))


def gaussian_noise(image: np.ndarray, sigma: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(image.astype(np.float32) + rng.normal(0, sigma, image.shape), 0, 255).astype(np.uint8)


def downscale(image: np.ndarray, factor: float) -> np.ndarray:
    h, w = image.shape[:2]
    small = cv2.resize(image, (max(1, int(w * factor)), max(1, int(h * factor))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


# --------------------------------------------------------------------------- #
# Perturbations avec transformation de la vérité terrain
# --------------------------------------------------------------------------- #
def rotate_sample(sample: Sample, angle: float) -> Sample:
    """Rotation sans perte (canevas agrandi) : les polygones sont transformés exactement."""
    h, w = sample.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    img = cv2.warpAffine(sample.image, M, (nw, nh), borderValue=(114, 114, 114))
    polys = [(np.c_[p, np.ones(len(p))] @ M.T).astype(np.float32) for p in sample.polygons]
    return Sample(img, polys, sample.classes.copy(), sample.image_id)


def occlude_sample(sample: Sample, frac: float, seed: int = 0) -> Sample:
    """Occulte une portion ``frac`` de la boîte de chaque objet par un rectangle gris."""
    rng = np.random.default_rng(seed)
    img = sample.image.copy()
    boxes = sample.boxes
    if len(boxes) == 0:  # pas de vérité terrain (ex. app) : 4 zones aléatoires
        h, w = sample.shape
        bw, bh = w * 0.3, h * 0.3
        boxes = np.array([[x, y, x + bw, y + bh] for x, y in zip(rng.uniform(0, w - bw, 4), rng.uniform(0, h - bh, 4))])
    for x0, y0, x1, y1 in boxes:
        bw, bh = x1 - x0, y1 - y0
        ow, oh = bw * np.sqrt(frac), bh * np.sqrt(frac)
        ox = x0 + rng.uniform(0, max(bw - ow, 1e-3))
        oy = y0 + rng.uniform(0, max(bh - oh, 1e-3))
        color = tuple(int(c) for c in rng.integers(60, 200, 3))
        cv2.rectangle(img, (int(ox), int(oy)), (int(ox + ow), int(oy + oh)), color, -1)
    return Sample(img, [p.copy() for p in sample.polygons], sample.classes.copy(), sample.image_id)


@dataclass(frozen=True)
class Perturbation:
    name: str
    label_fr: str
    category: str
    levels: tuple[float, ...]
    fn: Callable[[Sample, float, int], Sample]


def _img_only(f: Callable[[np.ndarray, float], np.ndarray]) -> Callable[[Sample, float, int], Sample]:
    def wrapped(s: Sample, level: float, seed: int = 0) -> Sample:
        return Sample(f(s.image, level), [p.copy() for p in s.polygons], s.classes.copy(), s.image_id)
    return wrapped


PERTURBATIONS: dict[str, Perturbation] = {
    "low_light": Perturbation("low_light", "Faible lumière / ombre", "Éclairage", (0.55, 0.3),
                              _img_only(low_light)),
    "overexposure": Perturbation("overexposure", "Surexposition", "Éclairage", (1.5, 2.0), _img_only(overexpose)),
    "gaussian_blur": Perturbation("gaussian_blur", "Flou de défocalisation", "Netteté & bruit", (1.5, 3.5),
                                  _img_only(gaussian_blur)),
    "motion_blur": Perturbation("motion_blur", "Flou de mouvement", "Netteté & bruit", (9, 21),
                                _img_only(lambda im, L: motion_blur(im, int(L), 30.0))),
    "gaussian_noise": Perturbation("gaussian_noise", "Bruit capteur", "Netteté & bruit", (15, 35),
                                   lambda s, lv, seed=0: Sample(gaussian_noise(s.image, lv, seed), [p.copy() for p in s.polygons], s.classes.copy(), s.image_id)),
    "downscale": Perturbation("downscale", "Perte de résolution", "Géométrie & échelle", (0.5, 0.25),
                              _img_only(downscale)),
    "rotation": Perturbation("rotation", "Rotation", "Géométrie & échelle", (10, 25),
                             lambda s, lv, seed=0: rotate_sample(s, lv)),
    "occlusion": Perturbation("occlusion", "Occlusion partielle", "Occlusion", (0.25, 0.5),
                              lambda s, lv, seed=0: occlude_sample(s, lv, seed)),
}
SEVERITY_NAMES = ("modérée", "sévère")


def apply_perturbation(sample: Sample, name: str, level: float, seed: int = 0) -> Sample:
    if name in ("clean", "none", None):
        return sample
    return PERTURBATIONS[name].fn(sample, level, seed)


def perturb_image(image: np.ndarray, name: str, severity: int = 0, seed: int = 0) -> np.ndarray:
    """Version « image seule » (utilisée par l'application Streamlit)."""
    if name in ("clean", "none", None):
        return image
    p = PERTURBATIONS[name]
    return p.fn(Sample(image), p.levels[min(severity, len(p.levels) - 1)], seed).image


# --------------------------------------------------------------------------- #
# Suite de robustesse
# --------------------------------------------------------------------------- #
def run_robustness_suite(predictors: dict, samples: Sequence[Sample], conf_threshold: float = 0.25,
                         perturbations: Sequence[str] | None = None, num_classes: int = NUM_CLASSES,
                         verbose: bool = True) -> pd.DataFrame:
    """Évalue chaque modèle sur les images propres puis perturbées (2 sévérités).

    Renvoie une ligne par (modèle, perturbation, sévérité) avec mAP@0.5, P/R/F1, IoU, Dice."""
    perturbations = list(perturbations or PERTURBATIONS)
    conditions = [("clean", "Référence (propre)", "Référence", "—", 0.0)]
    for name in perturbations:
        p = PERTURBATIONS[name]
        for sev, lv in zip(SEVERITY_NAMES, p.levels):
            conditions.append((name, p.label_fr, p.category, sev, lv))
    rows = []
    for name, label, cat, sev, lv in conditions:
        pert_samples = [apply_perturbation(s, name, lv, seed=i) for i, s in enumerate(samples)]
        for key, predictor in predictors.items():
            preds: list[Prediction] = [predictor.predict(s.image, conf=0.001) for s in pert_samples]
            det = detection_metrics(preds, pert_samples, num_classes, conf_threshold=conf_threshold,
                                    iou_thresholds=[0.5])
            det_ag = detection_metrics(preds, pert_samples, num_classes, conf_threshold=conf_threshold,
                                       class_agnostic=True, iou_thresholds=[0.5])
            seg = segmentation_metrics(preds, pert_samples, num_classes)
            rows.append({"model": key, "perturbation": name, "label": label, "category": cat, "severity": sev,
                         "level": lv, "map50": det["map50"], "map50_agnostic": det_ag["map50"],
                         "precision": det["precision"], "recall": det["recall"], "f1": det["f1"],
                         "fg_iou": seg["fg_iou"], "fg_dice": seg["fg_dice"],
                         "latency_ms": float(np.mean([p.inference_ms for p in preds])) if preds else np.nan})
        if verbose:
            print(f"  ✓ {label:<28} {sev}")
    return pd.DataFrame(rows)


def robustness_summary(df: pd.DataFrame, metric: str = "map50_agnostic") -> pd.DataFrame:
    """Rétention relative de la performance (métrique perturbée / métrique propre)."""
    clean = df[df.perturbation == "clean"].set_index("model")[metric]
    d = df[df.perturbation != "clean"].copy()
    d["clean"] = d.model.map(clean)
    d["retention"] = np.where(d["clean"] > 0, d[metric] / d["clean"], np.nan)
    d["drop_pct"] = 100 * (1 - d["retention"])
    return d


def resilience_ranking(df: pd.DataFrame, metric: str = "map50_agnostic") -> pd.DataFrame:
    s = robustness_summary(df, metric)
    out = s.groupby("model").agg(retention_moyenne=("retention", "mean"), pire_retention=("retention", "min"),
                                 chute_moyenne_pct=("drop_pct", "mean")).reset_index()
    worst = (s.dropna(subset=["retention"]).sort_values("retention").groupby("model").head(1)
             [["model", "label", "severity"]].copy())
    worst["pire_condition"] = worst["label"] + " (" + worst["severity"] + ")"
    out = out.merge(worst[["model", "pire_condition"]], on="model", how="left")
    return out.sort_values("retention_moyenne", ascending=False).reset_index(drop=True)
