"""Fonctions utilitaires : reproductibilité, device, E/S d'images robustes, JSON."""
from __future__ import annotations

import json
import logging
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

LOGGER_NAME = "ecovision"


def get_logger(name: str = LOGGER_NAME) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


log = get_logger()


# --------------------------------------------------------------------------- #
# Reproductibilité & matériel
# --------------------------------------------------------------------------- #
def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Fixe les graines aléatoires (Python, NumPy, PyTorch si disponible)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:  # pragma: no cover
        pass


def get_device(prefer: str = "auto") -> str:
    """Renvoie le device d'ENTRAÎNEMENT : ``cuda`` si disponible (mode auto), sinon ``cpu``.

    L'inférence, l'évaluation et l'application Streamlit utilisent explicitement ``cpu``.
    """
    prefer = (prefer or "auto").lower()
    if prefer == "cpu":
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if prefer == "cuda":
            log.warning("CUDA demandé mais indisponible : bascule sur CPU.")
    except ImportError:  # pragma: no cover
        pass
    return "cpu"


def hardware_summary() -> dict[str, Any]:
    info: dict[str, Any] = {"cpu_count": os.cpu_count()}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    except ImportError:  # pragma: no cover
        info["torch"] = None
    try:
        import ultralytics

        info["ultralytics"] = ultralytics.__version__
    except ImportError:  # pragma: no cover
        info["ultralytics"] = None
    info["opencv"] = cv2.__version__
    info["numpy"] = np.__version__
    return info


# --------------------------------------------------------------------------- #
# Entrées / sorties d'images (compatibles chemins non-ASCII sous Windows)
# --------------------------------------------------------------------------- #
class ImageLoadError(ValueError):
    """Image illisible, corrompue ou invalide."""


def validate_image(image: Any, min_side: int = 8) -> np.ndarray:
    """Vérifie qu'une image est exploitable : 3 canaux uint8, taille minimale, sans NaN."""
    if image is None or not isinstance(image, np.ndarray):
        raise ImageLoadError("L'image n'est pas un tableau NumPy.")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ImageLoadError(f"Forme d'image invalide : {image.shape}")
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if min(image.shape[:2]) < min_side:
        raise ImageLoadError(f"Image trop petite : {image.shape[:2]}")
    if np.issubdtype(image.dtype, np.floating):
        if np.isnan(image).any() or np.isinf(image).any():
            raise ImageLoadError("L'image contient des NaN/Inf.")
        image = np.clip(image * (255.0 if image.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(image)


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Décode des octets (upload Streamlit, téléchargement) en image BGR validée."""
    arr = np.frombuffer(data, dtype=np.uint8)
    if arr.size == 0:
        raise ImageLoadError("Fichier vide.")
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)  # applique l'orientation EXIF
    if img is None:
        raise ImageLoadError("Décodage impossible (fichier corrompu ou format non supporté).")
    return validate_image(img)


def load_image(path: str | Path) -> np.ndarray:
    """Charge une image en BGR uint8 (robuste aux accents dans les chemins Windows)."""
    path = Path(path)
    if not path.is_file():
        raise ImageLoadError(f"Fichier introuvable : {path}")
    return decode_image_bytes(np.fromfile(str(path), dtype=np.uint8).tobytes())


def save_image(path: str | Path, image_bgr: np.ndarray, quality: int = 92) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, image_bgr, params)
    if not ok:
        raise IOError(f"Échec d'encodage : {path}")
    buf.tofile(str(path))


def bgr2rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


# --------------------------------------------------------------------------- #
# Divers
# --------------------------------------------------------------------------- #
def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _default(o: Any) -> Any:
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return str(o)

    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_default), encoding="utf-8")


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextmanager
def timer(label: str = "", verbose: bool = True) -> Iterator[dict[str, float]]:
    out: dict[str, float] = {}
    t0 = time.perf_counter()
    try:
        yield out
    finally:
        out["seconds"] = time.perf_counter() - t0
        if verbose and label:
            log.info("%s : %.2f s", label, out["seconds"])
