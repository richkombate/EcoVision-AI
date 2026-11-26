"""Phase 3 (TDSP) — Prétraitement et augmentation de données visuelles (OpenCV / NumPy).

* Prétraitement : letterbox (redimensionnement sans déformation), normalisation, CLAHE
  (rehaussement du contraste en faible lumière), balance des blancs « gray world ».
* Augmentations conjointes image + masque (segmentation PyTorch) : retournements,
  rotations légères, échelle/recadrage, luminosité/contraste, teinte, flou, bruit.
* Mosaïque 2×2 (illustration de l'augmentation utilisée par YOLO).

Les augmentations YOLO (mosaic, HSV, flips, scale...) sont gérées nativement par ultralytics
et configurées dans ``Config.yolo_augment``.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class LetterboxMeta:
    scale: float
    pad_x: int
    pad_y: int
    orig_shape: tuple[int, int]
    new_size: int


def letterbox(image: np.ndarray, new_size: int, pad_value: int = 114,
              interpolation: int = cv2.INTER_LINEAR) -> tuple[np.ndarray, LetterboxMeta]:
    """Redimensionne en conservant le ratio puis complète en carré ``new_size``×``new_size``."""
    h, w = image.shape[:2]
    s = new_size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    resized = cv2.resize(image, (nw, nh), interpolation=interpolation)
    px, py = (new_size - nw) // 2, (new_size - nh) // 2
    shape = (new_size, new_size) + image.shape[2:]
    out = np.full(shape, pad_value, dtype=image.dtype)
    out[py:py + nh, px:px + nw] = resized
    return out, LetterboxMeta(s, px, py, (h, w), new_size)


def unletterbox(arr: np.ndarray, meta: LetterboxMeta, interpolation: int = cv2.INTER_NEAREST) -> np.ndarray:
    """Inverse de :func:`letterbox` (masque ou carte de probabilités ``(H, W[, C])``)."""
    h, w = meta.orig_shape
    nh, nw = max(1, round(h * meta.scale)), max(1, round(w * meta.scale))
    crop = arr[meta.pad_y:meta.pad_y + nh, meta.pad_x:meta.pad_x + nw]
    return cv2.resize(crop, (w, h), interpolation=interpolation)


def normalize(image_rgb: np.ndarray, mean: np.ndarray = IMAGENET_MEAN, std: np.ndarray = IMAGENET_STD) -> np.ndarray:
    return ((image_rgb.astype(np.float32) / 255.0) - mean) / std


def clahe_enhance(image_bgr: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    """CLAHE sur la luminance (espace LAB) : utile en faible lumière / contre-jour."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def gray_world_white_balance(image_bgr: np.ndarray) -> np.ndarray:
    img = image_bgr.astype(np.float32)
    means = img.reshape(-1, 3).mean(0)
    img *= means.mean() / np.maximum(means, 1e-6)
    return np.clip(img, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Augmentations élémentaires (image, masque optionnel)
# --------------------------------------------------------------------------- #
def hflip(image: np.ndarray, mask: np.ndarray | None = None):
    return image[:, ::-1].copy(), None if mask is None else mask[:, ::-1].copy()


def vflip(image: np.ndarray, mask: np.ndarray | None = None):
    return image[::-1].copy(), None if mask is None else mask[::-1].copy()


def rotate(image: np.ndarray, mask: np.ndarray | None, angle: float, scale: float = 1.0,
           pad_value: int = 114):
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    img = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=(pad_value,) * 3)
    msk = None if mask is None else cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST,
                                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return img, msk


def brightness_contrast(image: np.ndarray, alpha: float = 1.0, beta: float = 0.0) -> np.ndarray:
    """``alpha`` = contraste (gain), ``beta`` = luminosité (biais)."""
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)


def hsv_shift(image: np.ndarray, dh: float = 0.0, ds: float = 1.0, dv: float = 1.0) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + dh) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * ds, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * dv, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigmaX=max(sigma, 1e-3))


def add_gaussian_noise(image: np.ndarray, sigma: float, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    return np.clip(image.astype(np.float32) + rng.normal(0, sigma, image.shape), 0, 255).astype(np.uint8)


def random_scale_crop(image: np.ndarray, mask: np.ndarray | None, rng: np.random.Generator,
                      scale_range: tuple[float, float] = (0.7, 1.0)):
    h, w = image.shape[:2]
    s = rng.uniform(*scale_range)
    ch, cw = max(8, int(h * s)), max(8, int(w * s))
    y, x = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
    img = cv2.resize(image[y:y + ch, x:x + cw], (w, h), interpolation=cv2.INTER_LINEAR)
    msk = None if mask is None else cv2.resize(mask[y:y + ch, x:x + cw], (w, h), interpolation=cv2.INTER_NEAREST)
    return img, msk


class SegAugmenter:
    """Pipeline d'augmentation conjointe image/masque pour l'entraînement du U-Net."""

    def __init__(self, p_flip: float = 0.5, p_vflip: float = 0.1, max_rotation: float = 15.0,
                 p_rotate: float = 0.4, p_crop: float = 0.4, p_color: float = 0.8, p_blur: float = 0.15,
                 p_noise: float = 0.15, seed: int | None = None):
        self.p_flip, self.p_vflip, self.max_rotation, self.p_rotate = p_flip, p_vflip, max_rotation, p_rotate
        self.p_crop, self.p_color, self.p_blur, self.p_noise = p_crop, p_color, p_blur, p_noise
        self.rng = np.random.default_rng(seed)

    def __call__(self, image: np.ndarray, mask: np.ndarray):
        r = self.rng
        if r.random() < self.p_flip:
            image, mask = hflip(image, mask)
        if r.random() < self.p_vflip:
            image, mask = vflip(image, mask)
        if r.random() < self.p_crop:
            image, mask = random_scale_crop(image, mask, r)
        if r.random() < self.p_rotate:
            image, mask = rotate(image, mask, r.uniform(-self.max_rotation, self.max_rotation))
        if r.random() < self.p_color:
            image = brightness_contrast(image, r.uniform(0.7, 1.3), r.uniform(-30, 30))
            image = hsv_shift(image, r.uniform(-6, 6), r.uniform(0.7, 1.3), 1.0)
        if r.random() < self.p_blur:
            image = gaussian_blur(image, r.uniform(0.5, 1.8))
        if r.random() < self.p_noise:
            image = add_gaussian_noise(image, r.uniform(3, 12), r)
        return image, mask


def mosaic4(images: list[np.ndarray], size: int = 640, masks: list[np.ndarray] | None = None):
    """Mosaïque 2×2 (illustration de l'augmentation « mosaic » de YOLO)."""
    assert len(images) == 4, "La mosaïque nécessite 4 images."
    half = size // 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    mcanvas = np.zeros((size, size), np.uint8) if masks is not None else None
    for k, img in enumerate(images):
        lb, meta = letterbox(img, half)
        y, x = (k // 2) * half, (k % 2) * half
        canvas[y:y + half, x:x + half] = lb
        if masks is not None:
            ml, _ = letterbox(masks[k], half, pad_value=0, interpolation=cv2.INTER_NEAREST)
            mcanvas[y:y + half, x:x + half] = ml
    return canvas, mcanvas
