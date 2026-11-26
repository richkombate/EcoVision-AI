"""Fixtures partagées pour les tests pytest d'EcoVision AI."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from src.structures import Sample  # noqa: E402


def make_scene(h: int = 240, w: int = 320, seed: int = 0) -> Sample:
    """Scène simple : fond gris texturé + 2 objets colorés aux polygones connus."""
    rng = np.random.default_rng(seed)
    img = np.clip(rng.normal(110, 6, (h, w, 3)), 0, 255).astype(np.uint8)
    p1 = np.array([[40, 50], [130, 50], [130, 120], [40, 120]], np.float32)  # rectangle bleu
    p2 = np.array([[200, 140], [280, 150], [270, 210], [210, 200]], np.float32)  # quadrilatère rouge
    cv2.fillPoly(img, [p1.astype(np.int32)], (200, 80, 20))
    cv2.fillPoly(img, [p2.astype(np.int32)], (30, 30, 210))
    return Sample(img, [p1, p2], np.array([1, 0]), image_id=f"scene_{seed}")


@pytest.fixture
def scene() -> Sample:
    return make_scene()


@pytest.fixture(scope="session")
def mini_dataset(tmp_path_factory):
    """Mini-jeu synthétique (12 images) préparé dans un dossier temporaire."""
    from src.config import get_config
    from src.data_acquisition import acquire_dataset
    from src.data_preparation import prepare_dataset

    root = tmp_path_factory.mktemp("ecovision")
    cfg = get_config("smoke", work_root=str(root), n_synthetic=12, max_images=12, dataset_name="mini")
    data = prepare_dataset(cfg, acquire_dataset(cfg))
    return cfg, data
