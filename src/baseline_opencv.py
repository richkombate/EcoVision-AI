"""Modèle 1 — Baseline de traitement d'image classique (OpenCV, sans apprentissage profond).

Principe (heuristiques) :
1. estimation du fond par un grand filtre médian (le fond est supposé dominant et lisse) ;
2. distance colorimétrique LAB au fond → seuillage d'Otsu (avec plancher) ;
3. saillance chromatique : saturation HSV nettement supérieure à celle du fond ;
4. morphologie (ouverture / fermeture), remplissage des trous, ``cv2.findContours`` ;
5. filtrage par aire, score = solidité × contraste, classe via une règle de teinte HSV.

La « calibration » (:meth:`OpenCVBaseline.fit`) est une recherche en grille sur quelques
paramètres pour maximiser l'IoU déchet/fond sur le jeu d'entraînement. Cette référence
rapide illustre les limites des règles simples face aux scènes encombrées.
"""
from __future__ import annotations

import itertools
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .config import CLASS_NAMES
from .structures import Prediction, Sample


@dataclass
class BaselineParams:
    work_size: int = 512
    bg_kernel_frac: float = 0.6
    dist_floor: float = 15.0
    sat_delta: float = 60.0
    morph_kernel: int = 5
    min_area_frac: float = 0.001
    max_area_frac: float = 0.6


def classify_by_color(hsv_pixels: np.ndarray) -> int:
    """Règle naïve couleur → classe (volontairement simple, pour illustrer ses limites)."""
    if len(hsv_pixels) == 0:
        return CLASS_NAMES.index("other")
    h, s, v = np.median(hsv_pixels, axis=0)
    if s < 45:
        return CLASS_NAMES.index("paper_cardboard") if v > 165 else CLASS_NAMES.index("metal_glass")
    if 8 <= h <= 25 and s < 170:
        return CLASS_NAMES.index("paper_cardboard")  # brun / kraft
    if 85 <= h <= 130:
        return CLASS_NAMES.index("bottle_can")  # bleu / cyan
    return CLASS_NAMES.index("plastic")


class OpenCVBaseline:
    name = "baseline_opencv"

    def __init__(self, params: BaselineParams | None = None):
        self.params = params or BaselineParams()

    # ------------------------------------------------------------------ #
    def _work(self, image: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = image.shape[:2]
        s = min(1.0, self.params.work_size / max(h, w))
        img = cv2.resize(image, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else image
        return img, s

    def _maps(self, small: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = self.params
        blur = cv2.GaussianBlur(small, (5, 5), 0)
        # fond estimé sur une miniature (≈48 px) avec un très grand médian, puis ré-agrandi :
        # robuste aux gros objets, lisse les variations d'éclairage
        hs, ws = small.shape[:2]
        t = 48 / max(hs, ws)
        tiny = cv2.resize(blur, (max(3, round(ws * t)), max(3, round(hs * t))), interpolation=cv2.INTER_AREA)
        k = int(max(3, round(min(tiny.shape[:2]) * p.bg_kernel_frac)) // 2 * 2 + 1)
        bg = cv2.resize(cv2.medianBlur(tiny, k), (ws, hs), interpolation=cv2.INTER_LINEAR)
        lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab_bg = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32)
        dist = np.linalg.norm(lab - lab_bg, axis=2)
        dist_u8 = np.clip(dist * 2, 0, 255).astype(np.uint8)
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
        sat_diff = hsv[..., 1].astype(np.float32) - cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32)
        return dist_u8, sat_diff, hsv

    def foreground_mask(self, image: np.ndarray) -> np.ndarray:
        """Masque binaire déchet / fond (taille d'origine)."""
        small, _ = self._work(image)
        mask, _, _ = self._small_mask(small)
        return cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)

    def _small_mask(self, small: np.ndarray):
        p = self.params
        dist_u8, sat_diff, hsv = self._maps(small)
        otsu, _ = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = max(otsu, 2 * p.dist_floor)
        fg = (dist_u8 > thr) | (sat_diff > p.sat_delta)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.morph_kernel, p.morph_kernel))
        fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, k)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k, iterations=2)
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(fg)
        area_img = fg.shape[0] * fg.shape[1]
        kept = []
        for c in contours:
            a = cv2.contourArea(c)
            if p.min_area_frac * area_img <= a <= p.max_area_frac * area_img:
                kept.append(c)
        cv2.drawContours(filled, kept, -1, 1, thickness=cv2.FILLED)
        return filled, kept, (dist_u8, hsv, thr)

    def predict(self, image: np.ndarray, conf: float = 0.0) -> Prediction:
        t0 = time.perf_counter()
        H, W = image.shape[:2]
        small, s = self._work(image)
        _, contours, (dist_u8, hsv, thr) = self._small_mask(small)
        boxes, scores, classes, masks = [], [], [], []
        for c in contours:
            m_small = np.zeros(small.shape[:2], np.uint8)
            cv2.drawContours(m_small, [c], -1, 1, cv2.FILLED)
            sel = m_small.astype(bool)
            area = cv2.contourArea(c)
            hull = cv2.contourArea(cv2.convexHull(c)) or 1.0
            solidity = area / hull
            contrast = min(1.0, float(dist_u8[sel].mean()) / (2.0 * thr + 1e-6))
            score = float(np.clip(0.5 * solidity + 0.5 * contrast, 0, 0.99))  # heuristique jamais « certaine »
            if score < conf:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            boxes.append([x / s, y / s, (x + bw) / s, (y + bh) / s])
            scores.append(score)
            classes.append(classify_by_color(hsv[sel]))
            masks.append(cv2.resize(m_small, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool))
        ms = (time.perf_counter() - t0) * 1000
        if not boxes:
            pred = Prediction.empty((H, W), self.name, with_masks=True)
            pred.inference_ms = ms
            return pred
        return Prediction(np.array(boxes), np.array(scores), np.array(classes), (H, W),
                          masks=np.stack(masks), model_name=self.name, inference_ms=ms)

    # ------------------------------------------------------------------ #
    def fit(self, samples: Sequence[Sample], grid: dict | None = None, verbose: bool = True) -> dict:
        """Calibration par recherche en grille (critère : IoU binaire cumulée)."""
        grid = grid or {"dist_floor": [8.0, 15.0, 25.0], "sat_delta": [35.0, 60.0, 90.0], "morph_kernel": [3, 7]}
        smalls = []
        for smp in samples:
            small, _ = self._work(smp.image)
            gt = cv2.resize(smp.binary_mask().astype(np.uint8), (small.shape[1], small.shape[0]),
                            interpolation=cv2.INTER_NEAREST).astype(bool)
            smalls.append((small, gt))
        best, results = (-1.0, None), []
        keys = list(grid)
        for values in itertools.product(*(grid[k] for k in keys)):
            for k, v in zip(keys, values):
                setattr(self.params, k, v)
            inter = union = 0
            for small, gt in smalls:
                m = self._small_mask(small)[0].astype(bool)
                inter += np.logical_and(m, gt).sum()
                union += np.logical_or(m, gt).sum()
            iou = inter / union if union else 1.0
            results.append({**dict(zip(keys, values)), "fg_iou": float(iou)})
            if iou > best[0]:
                best = (iou, dict(zip(keys, values)))
        for k, v in best[1].items():
            setattr(self.params, k, v)
        if verbose:
            print(f"[Baseline] meilleurs paramètres {best[1]} → IoU={best[0]:.3f}")
        return {"best_params": best[1], "best_iou": float(best[0]), "grid": results}

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self.params), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "OpenCVBaseline":
        p = Path(path)
        if not p.is_file():
            return cls()
        return cls(BaselineParams(**json.loads(p.read_text(encoding="utf-8"))))
