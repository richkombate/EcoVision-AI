"""Structures de données communes : vérité terrain (``Sample``) et prédiction (``Prediction``).

Tous les modèles (OpenCV, YOLO, YOLO-seg, U-Net) renvoient une ``Prediction`` au même
format, ce qui permet une évaluation et une comparaison strictement homogènes.
Coordonnées : pixels de l'image d'origine, boîtes au format ``xyxy``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


def polygon_to_box(poly: np.ndarray) -> np.ndarray:
    poly = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
    return np.array([poly[:, 0].min(), poly[:, 1].min(), poly[:, 0].max(), poly[:, 1].max()], dtype=np.float32)


def polygon_area(poly: np.ndarray) -> float:
    """Aire d'un polygone (formule du lacet)."""
    p = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def rasterize_polygon(poly: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape[:2], dtype=np.uint8)
    pts = np.round(np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2)).astype(np.int32)
    cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


@dataclass
class Sample:
    """Image annotée : polygones (pixels) + identifiants de classes."""

    image: np.ndarray  # BGR uint8 (H, W, 3)
    polygons: list[np.ndarray] = field(default_factory=list)  # chacun (N, 2) float32
    classes: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    image_id: str = ""

    @property
    def shape(self) -> tuple[int, int]:
        return self.image.shape[:2]

    @property
    def boxes(self) -> np.ndarray:
        if not self.polygons:
            return np.zeros((0, 4), dtype=np.float32)
        return np.stack([polygon_to_box(p) for p in self.polygons]).astype(np.float32)

    @property
    def areas(self) -> np.ndarray:
        return np.array([polygon_area(p) for p in self.polygons], dtype=np.float64)

    def instance_masks(self) -> np.ndarray:
        if not self.polygons:
            return np.zeros((0, *self.shape), dtype=bool)
        return np.stack([rasterize_polygon(p, self.shape) for p in self.polygons])

    def semantic_mask(self) -> np.ndarray:
        """Masque sémantique : 0 = fond, c + 1 = classe c. Les gros objets sont peints d'abord."""
        mask = np.zeros(self.shape, dtype=np.uint8)
        order = np.argsort(-self.areas) if self.polygons else []
        for i in order:
            pts = np.round(self.polygons[i].reshape(-1, 1, 2)).astype(np.int32)
            cv2.fillPoly(mask, [pts], int(self.classes[i]) + 1)
        return mask

    def binary_mask(self) -> np.ndarray:
        return self.semantic_mask() > 0

    def copy(self) -> "Sample":
        return Sample(self.image.copy(), [p.copy() for p in self.polygons], self.classes.copy(), self.image_id)


@dataclass
class Prediction:
    """Sortie normalisée d'un modèle."""

    boxes: np.ndarray  # (N, 4) xyxy float32
    scores: np.ndarray  # (N,)
    classes: np.ndarray  # (N,) int
    image_shape: tuple[int, int]
    masks: np.ndarray | None = None  # (N, H, W) bool — instances
    semantic_mask: np.ndarray | None = None  # (H, W) uint8 — 0 fond, c+1 classe
    model_name: str = ""
    inference_ms: float = 0.0

    def __post_init__(self) -> None:
        self.boxes = np.asarray(self.boxes, dtype=np.float32).reshape(-1, 4)
        self.scores = np.asarray(self.scores, dtype=np.float32).reshape(-1)
        self.classes = np.asarray(self.classes, dtype=np.int64).reshape(-1)
        if not (len(self.boxes) == len(self.scores) == len(self.classes)):
            raise ValueError("boxes, scores et classes doivent avoir la même longueur.")
        if self.masks is not None and len(self.masks) != len(self.boxes):
            raise ValueError("Le nombre de masques d'instance doit égaler le nombre de boîtes.")

    def __len__(self) -> int:
        return len(self.scores)

    @property
    def has_masks(self) -> bool:
        return self.masks is not None or self.semantic_mask is not None

    @classmethod
    def empty(cls, image_shape: tuple[int, int], model_name: str = "", with_masks: bool = False) -> "Prediction":
        h, w = image_shape[:2]
        return cls(
            boxes=np.zeros((0, 4), np.float32), scores=np.zeros(0, np.float32), classes=np.zeros(0, np.int64),
            image_shape=(h, w), masks=np.zeros((0, h, w), bool) if with_masks else None, model_name=model_name,
        )

    def subset(self, keep: np.ndarray) -> "Prediction":
        keep = np.asarray(keep)
        return Prediction(
            boxes=self.boxes[keep], scores=self.scores[keep], classes=self.classes[keep],
            image_shape=self.image_shape, masks=None if self.masks is None else self.masks[keep],
            semantic_mask=self.semantic_mask, model_name=self.model_name, inference_ms=self.inference_ms,
        )

    def foreground_mask(self) -> np.ndarray | None:
        """Masque binaire « déchet vs fond » (None pour un modèle de détection pure)."""
        if self.semantic_mask is not None:
            return self.semantic_mask > 0
        if self.masks is not None:
            if len(self.masks) == 0:
                return np.zeros(self.image_shape, dtype=bool)
            return self.masks.any(axis=0)
        return None

    def to_semantic(self) -> np.ndarray | None:
        """Masque sémantique (instances peintes par score croissant)."""
        if self.semantic_mask is not None:
            return self.semantic_mask
        if self.masks is None:
            return None
        sem = np.zeros(self.image_shape, dtype=np.uint8)
        for i in np.argsort(self.scores):
            sem[self.masks[i]] = int(self.classes[i]) + 1
        return sem
