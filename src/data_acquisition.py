"""Phase 2 (TDSP) — Acquisition des données.

* Source principale : **TACO** (Trash Annotations in Context, http://tacodataset.org/),
  1 500 photos de déchets en contexte réel annotées au format COCO (polygones + boîtes,
  60 catégories / 28 super-catégories). Les annotations sont téléchargées depuis GitHub,
  les images depuis l'hébergement officiel TACO (miniatures 640 px par défaut).
* Source de secours : **jeu synthétique** procédural (OpenCV) au même format COCO, utilisé
  automatiquement si le réseau est indisponible, ou pour les tests à blanc.
"""
from __future__ import annotations

import json
import math
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import Config
from .utils import get_logger, save_image, save_json

log = get_logger()

TACO_ANNOTATIONS_URL = "https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations.json"
USER_AGENT = "Mozilla/5.0 (EcoVisionAI research project)"


# --------------------------------------------------------------------------- #
# Téléchargement
# --------------------------------------------------------------------------- #
def download_file(url: str, dest: Path, timeout: float = 20.0, retries: int = 2) -> bool:
    """Télécharge ``url`` vers ``dest`` (écriture atomique). Renvoie True si succès."""
    dest = Path(dest)
    if dest.is_file() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for _ in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            if tmp.stat().st_size == 0:
                raise IOError("fichier vide")
            tmp.replace(dest)
            return True
        except Exception:  # noqa: BLE001 - on réessaie puis on abandonne proprement
            tmp.unlink(missing_ok=True)
    return False


def download_taco(dest_dir: Path, max_images: int | None = None, seed: int = 42, workers: int = 8,
                  use_thumbnails: bool = True) -> dict[str, Any]:
    """Télécharge les annotations TACO puis un sous-échantillon reproductible d'images."""
    dest_dir = Path(dest_dir)
    ann_path = dest_dir / "annotations.json"
    if not download_file(TACO_ANNOTATIONS_URL, ann_path, timeout=60):
        raise ConnectionError("Impossible de télécharger les annotations TACO.")
    coco = json.loads(ann_path.read_text(encoding="utf-8"))
    images = coco["images"]
    rng = np.random.default_rng(seed)
    if max_images and max_images < len(images):
        idx = np.sort(rng.choice(len(images), size=max_images, replace=False))
        images = [images[i] for i in idx]
    img_dir = dest_dir / "images"

    def _job(info: dict) -> tuple[int, bool]:
        url = (info.get("flickr_640_url") if use_thumbnails else None) or info.get("flickr_url")
        return info["id"], bool(url) and download_file(url, img_dir / info["file_name"])

    ok_ids: list[int] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_job, im) for im in images]
        for i, fut in enumerate(as_completed(futures), 1):
            img_id, ok = fut.result()
            if ok:
                ok_ids.append(img_id)
            if i % 100 == 0 or i == len(futures):
                log.info("TACO : %d/%d images traitées (%d OK)", i, len(futures), len(ok_ids))
    return {"annotations": ann_path, "images_dir": img_dir, "image_ids": sorted(ok_ids),
            "n_requested": len(images), "n_downloaded": len(ok_ids)}


# --------------------------------------------------------------------------- #
# Jeu synthétique de secours (format COCO identique à TACO)
# --------------------------------------------------------------------------- #
SYNTH_CATEGORIES = [
    {"id": 0, "name": "Clear plastic bottle", "supercategory": "Bottle", "kind": "bottle"},
    {"id": 1, "name": "Drink can", "supercategory": "Can", "kind": "can"},
    {"id": 2, "name": "Single-use carrier bag", "supercategory": "Plastic bag & wrapper", "kind": "bag"},
    {"id": 3, "name": "Other plastic wrapper", "supercategory": "Plastic bag & wrapper", "kind": "wrapper"},
    {"id": 4, "name": "Normal paper", "supercategory": "Paper", "kind": "paper"},
    {"id": 5, "name": "Corrugated carton", "supercategory": "Carton", "kind": "carton"},
    {"id": 6, "name": "Glass jar", "supercategory": "Glass jar", "kind": "jar"},
    {"id": 7, "name": "Scrap metal", "supercategory": "Scrap metal", "kind": "scrap"},
    {"id": 8, "name": "Cigarette", "supercategory": "Cigarette", "kind": "cigarette"},
    {"id": 9, "name": "Food waste", "supercategory": "Food waste", "kind": "food"},
]
# Fréquences volontairement déséquilibrées (comme dans la réalité)
SYNTH_WEIGHTS = np.array([0.14, 0.12, 0.16, 0.12, 0.10, 0.08, 0.05, 0.07, 0.10, 0.06])
BACKGROUNDS = {  # couleurs BGR de base
    "grass": (60, 120, 70), "asphalt": (95, 95, 95), "sand": (140, 180, 200),
    "soil": (50, 75, 100), "tiles": (170, 170, 160), "gutter": (70, 80, 75),
}


def _rotate(pts: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return pts @ np.array([[c, s], [-s, c]], dtype=np.float32)


def _blob(rng: np.random.Generator, r: float, n: int = 20, rough: float = 0.3) -> np.ndarray:
    ang = np.sort(rng.uniform(0, 2 * np.pi, n))
    noise = rng.normal(0, rough, n)
    noise = np.convolve(np.r_[noise[-2:], noise, noise[:2]], np.ones(3) / 3, "same")[2:-2]
    rad = r * np.clip(1 + noise, 0.45, 1.6)
    return np.stack([rad * np.cos(ang), rad * np.sin(ang)], 1).astype(np.float32)


def _shape(kind: str, rng: np.random.Generator, scale: float) -> np.ndarray:
    """Polygone local (centré en 0) pour un type d'objet."""
    if kind == "bottle":
        L, W = scale * rng.uniform(0.9, 1.3), scale * rng.uniform(0.28, 0.38)
        return np.array([[-L / 2, -W / 2], [0.22 * L, -W / 2], [0.34 * L, -W * 0.18], [L / 2, -W * 0.18],
                         [L / 2, W * 0.18], [0.34 * L, W * 0.18], [0.22 * L, W / 2], [-L / 2, W / 2]], np.float32)
    if kind == "can":
        L, W = scale * rng.uniform(0.45, 0.6), scale * rng.uniform(0.25, 0.32)
        pts = np.array([[-L / 2, -W / 2], [0, -W / 2], [L / 2, -W / 2], [L / 2, W / 2], [0, W / 2], [-L / 2, W / 2]], np.float32)
        pts[[1, 4], 1] *= rng.uniform(0.6, 1.0)  # canette écrasée
        return pts
    if kind in ("bag", "food"):
        return _blob(rng, scale * (0.5 if kind == "bag" else 0.3), n=22, rough=0.25)
    if kind in ("wrapper", "scrap"):
        return _blob(rng, scale * 0.3, n=14, rough=0.45)
    if kind in ("paper", "carton"):
        L, W = scale * rng.uniform(0.5, 0.9), scale * rng.uniform(0.4, 0.7)
        pts = np.array([[-L / 2, -W / 2], [L / 2, -W / 2], [L / 2, W / 2], [-L / 2, W / 2]], np.float32)
        return pts + rng.normal(0, scale * 0.04, pts.shape).astype(np.float32)
    if kind == "jar":
        t = np.linspace(0, 2 * np.pi, 18, endpoint=False)
        r = scale * 0.28
        return np.stack([r * np.cos(t) * 0.8, r * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.6], 1).astype(np.float32)
    if kind == "cigarette":
        L, W = scale * rng.uniform(0.18, 0.28), scale * 0.05
        return np.array([[-L / 2, -W / 2], [L / 2, -W / 2], [L / 2, W / 2], [-L / 2, W / 2]], np.float32)
    raise ValueError(kind)


def _palette(kind: str, rng: np.random.Generator) -> tuple[tuple[int, int, int], float]:
    """Couleur BGR de base et opacité selon le type d'objet."""
    choices = {
        "bottle": [((230, 220, 200), 0.55), ((60, 140, 60), 0.8), ((40, 70, 120), 0.85)],
        "can": [((40, 40, 200), 1.0), ((180, 80, 20), 1.0), ((190, 190, 195), 1.0), ((40, 150, 40), 1.0)],
        "bag": [((245, 245, 245), 0.85), ((30, 30, 30), 0.9), ((200, 120, 40), 0.8)],
        "wrapper": [((0, 200, 240), 1.0), ((40, 40, 220), 1.0), ((200, 60, 160), 1.0)],
        "paper": [((235, 240, 245), 1.0), ((200, 225, 235), 1.0)],
        "carton": [((80, 130, 175), 1.0), ((60, 105, 150), 1.0)],
        "jar": [((200, 215, 190), 0.6), ((150, 200, 160), 0.65)],
        "scrap": [((150, 150, 155), 1.0), ((90, 100, 120), 1.0)],
        "cigarette": [((235, 240, 245), 1.0)],
        "food": [((30, 70, 110), 1.0), ((40, 120, 150), 1.0)],
    }[kind]
    return choices[int(rng.integers(len(choices)))]


def _background(rng: np.random.Generator, w: int, h: int) -> tuple[np.ndarray, str]:
    kind = list(BACKGROUNDS)[int(rng.integers(len(BACKGROUNDS)))]
    base = np.array(BACKGROUNDS[kind], np.float32) * rng.uniform(0.8, 1.2)
    img = np.empty((h, w, 3), np.float32)
    img[:] = base
    coarse = cv2.GaussianBlur(rng.normal(0, 25, (h, w, 3)).astype(np.float32), (0, 0), 6)
    fine = rng.normal(0, 12, (h, w, 3)).astype(np.float32)
    img += coarse + fine
    if kind == "grass":
        for _ in range(int(w * h / 400)):
            x, y = int(rng.integers(w)), int(rng.integers(h))
            col = tuple(float(v) for v in base * rng.uniform(0.6, 1.4))
            cv2.line(img, (x, y), (x + int(rng.integers(-4, 5)), y - int(rng.integers(4, 12))), col, 1)
    elif kind == "tiles":
        step = int(rng.integers(40, 90))
        for v in range(0, max(w, h), step):
            cv2.line(img, (v, 0), (v, h), (110, 110, 105), 2)
            cv2.line(img, (0, v), (w, v), (110, 110, 105), 2)
    # éclairage : gradient directionnel + ombre portée éventuelle
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = rng.uniform(0, 2 * np.pi)
    grad = (np.cos(a) * xx / w + np.sin(a) * yy / h)
    grad = 1.0 + rng.uniform(0.1, 0.4) * (grad - grad.mean())
    img *= grad[..., None]
    if rng.random() < 0.35:
        shadow = np.zeros((h, w), np.uint8)
        cv2.fillPoly(shadow, [(_blob(rng, min(w, h) * 0.5, 10, 0.3) + [rng.uniform(0, w), rng.uniform(0, h)]).astype(np.int32)], 1)
        img[shadow.astype(bool)] *= rng.uniform(0.55, 0.8)
    return img, kind


def _paint(img: np.ndarray, poly: np.ndarray, kind: str, rng: np.random.Generator, angle: float) -> None:
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
    m = mask.astype(bool)
    color, alpha = _palette(kind, rng)
    layer = np.empty_like(img)
    layer[:] = color
    layer += rng.normal(0, 10, img.shape).astype(np.float32)
    x0, y0 = poly.min(0)
    x1, y1 = poly.max(0)
    cx, cy = poly.mean(0)
    # ombrage cylindrique / reflet selon l'axe principal
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = (-(xx - cx) * math.sin(angle) + (yy - cy) * math.cos(angle)) / max(x1 - x0, y1 - y0, 1)
    shade = 1.15 - 1.2 * np.abs(d)
    if kind in ("can", "bottle", "jar", "scrap"):
        layer *= np.clip(shade, 0.5, 1.4)[..., None]
    if kind == "can":
        for k in range(2):
            off = (k + 1) * 0.3 * (x1 - x0)
            p = (int(x0 + off), int(y0)), (int(x0 + off), int(y1))
            cv2.line(layer, *p, tuple(float(v) for v in rng.integers(0, 255, 3)), max(2, int((x1 - x0) * 0.06)))
    if kind in ("paper", "carton"):
        for k in range(int(rng.integers(3, 9))):
            yk = y0 + (k + 1) * (y1 - y0) / 10
            col = (120, 120, 120) if kind == "paper" else (50, 85, 120)
            cv2.line(layer, (int(x0), int(yk)), (int(x1), int(yk)), col, 1)
    if kind in ("bag", "wrapper"):
        for _ in range(int(rng.integers(3, 8))):
            p1 = poly[int(rng.integers(len(poly)))]
            cv2.line(layer, tuple(np.round(p1).astype(int)), (int(cx), int(cy)),
                     tuple(float(v) * 0.75 for v in color), int(rng.integers(1, 4)))
    if kind == "bottle":  # bouchon coloré au bout du goulot
        tip = poly[3:5].mean(0)
        cv2.circle(layer, tuple(np.round(tip).astype(int)), max(2, int(0.12 * min(x1 - x0, y1 - y0) + 2)),
                   tuple(float(v) for v in rng.integers(0, 255, 3)), -1)
    if kind == "cigarette":
        tip = poly[[0, 3]].mean(0)
        cv2.circle(layer, tuple(np.round(tip).astype(int)), max(2, int(0.25 * min(x1 - x0, y1 - y0) + 1)), (60, 140, 220), -1)
    img[m] = alpha * layer[m] + (1 - alpha) * img[m]


def generate_synthetic_dataset(out_dir: Path, n_images: int = 100, size: tuple[int, int] = (640, 480),
                               seed: int = 42, max_objects: int = 6) -> dict[str, Any]:
    """Génère un jeu d'images synthétiques de déchets annotées (COCO : polygones + boîtes).

    Variabilité volontaire : 6 arrière-plans, gradients d'éclairage, ombres, flou, bruit,
    sur/sous-exposition — pour que l'EDA et les tests de robustesse restent pertinents."""
    out_dir = Path(out_dir)
    meta_path = out_dir / "meta.json"
    meta = {"n_images": n_images, "size": list(size), "seed": seed, "version": 2}
    ann_path = out_dir / "annotations.json"
    if meta_path.is_file() and ann_path.is_file() and json.loads(meta_path.read_text()) == meta:
        log.info("Jeu synthétique déjà présent (%d images) : réutilisation.", n_images)
        coco = json.loads(ann_path.read_text())
        return {"annotations": ann_path, "images_dir": out_dir / "images",
                "image_ids": [im["id"] for im in coco["images"]], "n_downloaded": n_images}
    if out_dir.exists():
        shutil.rmtree(out_dir)
    rng = np.random.default_rng(seed)
    w, h = size
    images, annotations = [], []
    ann_id = 0
    for i in range(n_images):
        img, bg = _background(rng, w, h)
        n_obj = int(rng.integers(1, max_objects + 1))
        placed: list[np.ndarray] = []
        for _ in range(n_obj):
            cat = SYNTH_CATEGORIES[int(rng.choice(len(SYNTH_CATEGORIES), p=SYNTH_WEIGHTS / SYNTH_WEIGHTS.sum()))]
            for _try in range(40):
                scale = min(w, h) * rng.uniform(0.15, 0.55)
                angle = rng.uniform(0, 2 * np.pi)
                poly = _rotate(_shape(cat["kind"], rng, scale), angle) + np.array(
                    [rng.uniform(0, w), rng.uniform(0, h)], np.float32)
                x0, y0 = poly.min(0)
                x1, y1 = poly.max(0)
                if x0 < 2 or y0 < 2 or x1 > w - 3 or y1 > h - 3:
                    continue
                box = np.array([x0, y0, x1, y1])
                if any(not (box[2] < b[0] - 4 or box[0] > b[2] + 4 or box[3] < b[1] - 4 or box[1] > b[3] + 4) for b in placed):
                    continue
                _paint(img, poly, cat["kind"], rng, angle)
                placed.append(box)
                annotations.append({
                    "id": ann_id, "image_id": i, "category_id": cat["id"], "iscrowd": 0,
                    "segmentation": [np.round(poly.reshape(-1), 1).tolist()],
                    "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)],
                    "area": float(cv2.contourArea(poly.astype(np.float32))),
                })
                ann_id += 1
                break
        # conditions de prise de vue variées
        img *= rng.uniform(0.55, 1.35)
        if rng.random() < 0.2:
            img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.8, 2.0))
        if rng.random() < 0.3:
            img += rng.normal(0, rng.uniform(4, 12), img.shape).astype(np.float32)
        out = np.clip(img, 0, 255).astype(np.uint8)
        fname = f"synth_{i:05d}.jpg"
        save_image(out_dir / "images" / fname, out, quality=int(rng.integers(75, 96)))
        images.append({"id": i, "width": w, "height": h, "file_name": fname, "background": bg})
    coco = {
        "info": {"description": "EcoVision AI — jeu synthétique de secours", "seed": seed},
        "images": images, "annotations": annotations,
        "categories": [{k: c[k] for k in ("id", "name", "supercategory")} for c in SYNTH_CATEGORIES],
    }
    save_json(coco, ann_path)
    save_json(meta, meta_path)
    log.info("Jeu synthétique généré : %d images, %d objets → %s", n_images, len(annotations), out_dir)
    return {"annotations": ann_path, "images_dir": out_dir / "images",
            "image_ids": list(range(n_images)), "n_downloaded": n_images}


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def acquire_dataset(cfg: Config) -> dict[str, Any]:
    """Acquiert les données selon ``cfg.data_source`` (auto → TACO puis repli synthétique)."""
    cfg.make_dirs()
    source = cfg.data_source.lower()
    if source in ("auto", "taco"):
        try:
            max_imgs = cfg.max_images or None
            res = download_taco(cfg.raw_dir / "taco", max_imgs, cfg.seed, cfg.download_workers)
            needed = min(20, res["n_requested"])
            if res["n_downloaded"] < needed:
                raise ConnectionError(f"seulement {res['n_downloaded']} images TACO téléchargées")
            res["source"] = "taco"
            log.info("Source de données : TACO (%d images)", res["n_downloaded"])
            return res
        except Exception as exc:  # noqa: BLE001
            if source == "taco":
                raise
            log.warning("TACO indisponible (%s) → repli sur le jeu synthétique.", exc)
    sub = "synthetic_smoke" if cfg.mode == "smoke" else "synthetic"
    res = generate_synthetic_dataset(cfg.raw_dir / sub, cfg.n_synthetic, tuple(cfg.synthetic_size), cfg.seed)
    res["source"] = "synthetic"
    return res
