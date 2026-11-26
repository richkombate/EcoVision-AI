"""Phase 2 (TDSP) — Nettoyage, harmonisation des labels, découpage train/val/test et export.

Format de sortie (compatible ultralytics YOLO détection ET segmentation) ::

    data/processed/<dataset>/
        images/{train,val,test}/*.jpg
        labels/{train,val,test}/*.txt   # « cls x1 y1 x2 y2 ... » (polygones normalisés)
        masks/{train,val,test}/*.png    # masques sémantiques (0 = fond, c+1 = classe c)
        images.csv, objects.csv, cleaning_report.json, data.yaml

Remarque : ultralytics convertit automatiquement les polygones en boîtes pour la tâche
« detect » ; un unique jeu de labels sert donc aux deux modèles YOLO.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml

from .config import CLASS_NAMES, Config
from .metrics import size_bucket
from .structures import Sample, polygon_area
from .utils import ImageLoadError, get_logger, load_image, save_image, save_json

log = get_logger()
SPLITS = ("train", "val", "test")

# --------------------------------------------------------------------------- #
# Harmonisation des labels TACO (60 catégories → 5 classes métier)
# --------------------------------------------------------------------------- #
TACO_SUPERCATEGORY_MAP: dict[str, str] = {
    "Bottle": "bottle_can", "Can": "bottle_can",
    "Carton": "paper_cardboard", "Paper": "paper_cardboard", "Paper bag": "paper_cardboard",
    "Aluminium foil": "metal_glass", "Broken glass": "metal_glass", "Glass jar": "metal_glass",
    "Pop tab": "metal_glass", "Scrap metal": "metal_glass",
    "Plastic bag & wrapper": "plastic", "Plastic container": "plastic", "Plastic glooves": "plastic",
    "Plastic utensils": "plastic", "Other plastic": "plastic", "Styrofoam piece": "plastic",
    "Squeezable tube": "plastic", "Blister pack": "plastic", "Bottle cap": "plastic", "Lid": "plastic",
    "Cup": "plastic", "Straw": "plastic",
    "Battery": "other", "Cigarette": "other", "Food waste": "other", "Rope & strings": "other",
    "Shoe": "other", "Unlabeled litter": "other",
}
# Exceptions au niveau de la catégorie fine (le matériau prime sur la forme)
TACO_CATEGORY_OVERRIDES: dict[str, str] = {
    "Metal bottle cap": "metal_glass", "Metal lid": "metal_glass", "Glass cup": "metal_glass",
    "Aluminium blister pack": "metal_glass", "Paper cup": "paper_cardboard",
    "Paper straw": "paper_cardboard", "Plastified paper bag": "paper_cardboard",
}


def map_category(name: str, supercategory: str) -> str | None:
    """Associe une catégorie TACO (ou synthétique) à l'une des 5 classes cibles."""
    if name in TACO_CATEGORY_OVERRIDES:
        return TACO_CATEGORY_OVERRIDES[name]
    return TACO_SUPERCATEGORY_MAP.get(supercategory)


def class_mapping_table(categories: list[dict]) -> pd.DataFrame:
    rows = [{"catégorie_source": c["name"], "super_catégorie": c.get("supercategory", ""),
             "classe_cible": map_category(c["name"], c.get("supercategory", ""))} for c in categories]
    return pd.DataFrame(rows).sort_values(["classe_cible", "super_catégorie"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Hachage perceptuel (détection de quasi-doublons → pas de fuite train/test)
# --------------------------------------------------------------------------- #
def dhash_bits(image_bgr: np.ndarray, hash_size: int = 8) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).reshape(-1)


def group_near_duplicates(bits: np.ndarray, max_hamming: int = 4) -> np.ndarray:
    """Regroupe les images dont la distance de Hamming dHash est <= ``max_hamming``."""
    n = len(bits)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    b = bits.astype(np.int32)
    ham = b @ (1 - b).T + (1 - b) @ b.T
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(*np.where(np.triu(ham <= max_hamming, k=1))):
        ri, rj = find(int(i)), find(int(j))
        if ri != rj:
            parent[rj] = ri
    roots = [find(i) for i in range(n)]
    _, groups = np.unique(roots, return_inverse=True)
    return groups.astype(np.int64)


# --------------------------------------------------------------------------- #
# Découpage train / val / test sans fuite
# --------------------------------------------------------------------------- #
def split_dataset(df: pd.DataFrame, val_ratio: float = 0.15, test_ratio: float = 0.15, seed: int = 42,
                  group_col: str = "group", strat_col: str = "dominant_class") -> pd.Series:
    """Découpage par GROUPE (quasi-doublons ensemble) et stratifié sur la classe dominante.

    Garantit qu'aucune image (ni quasi-doublon) n'apparaît dans deux ensembles."""
    from sklearn.model_selection import StratifiedGroupKFold

    n = len(df)
    groups = df[group_col].to_numpy() if group_col in df else np.arange(n)
    if len(np.unique(groups)) < 3:
        groups = np.arange(n)
    uniq = np.unique(groups)
    split = np.array(["train"] * n, dtype=object)
    if len(uniq) < 20:  # petits jeux (tests) : découpage manuel déterministe
        rng = np.random.default_rng(seed)
        order = rng.permutation(uniq)
        n_test = max(1, int(round(len(uniq) * test_ratio))) if len(uniq) >= 3 else 0
        n_val = max(1, int(round(len(uniq) * val_ratio))) if len(uniq) >= 2 else 0
        split[np.isin(groups, order[:n_test])] = "test"
        split[np.isin(groups, order[n_test:n_test + n_val])] = "val"
        return pd.Series(split, index=df.index, name="split")
    y = df[strat_col].astype(str).to_numpy() if strat_col in df else np.zeros(n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        k_test = max(2, int(round(1 / test_ratio)))
        _, test_idx = next(StratifiedGroupKFold(k_test, shuffle=True, random_state=seed).split(np.zeros(n), y, groups))
        rest = np.setdiff1d(np.arange(n), test_idx)
        k_val = max(2, int(round((1 - test_ratio) / val_ratio)))
        _, val_rel = next(StratifiedGroupKFold(k_val, shuffle=True, random_state=seed).split(
            np.zeros(len(rest)), y[rest], groups[rest]))
    split[test_idx] = "test"
    split[rest[val_rel]] = "val"
    return pd.Series(split, index=df.index, name="split")


def check_no_leakage(images_df: pd.DataFrame) -> dict[str, Any]:
    """Vérifie l'absence de fuite : images, fichiers et groupes de quasi-doublons disjoints."""
    res: dict[str, Any] = {}
    for col in ("file_name", "group", "md5"):
        if col not in images_df:
            continue
        sets = {s: set(images_df.loc[images_df.split == s, col]) for s in SPLITS}
        res[col] = {f"{a}∩{b}": len(sets[a] & sets[b]) for a, b in (("train", "val"), ("train", "test"), ("val", "test"))}
    res["ok"] = all(v == 0 for d in res.values() if isinstance(d, dict) for v in d.values())
    return res


# --------------------------------------------------------------------------- #
# Labels YOLO
# --------------------------------------------------------------------------- #
def polygon_to_yolo_line(cls: int, poly: np.ndarray, w: int, h: int) -> str:
    p = np.asarray(poly, dtype=np.float64).reshape(-1, 2) / np.array([w, h])
    p = np.clip(p, 0.0, 1.0)
    return f"{int(cls)} " + " ".join(f"{v:.6f}" for v in p.reshape(-1))


def read_yolo_label(path: Path, w: int, h: int) -> tuple[list[np.ndarray], np.ndarray]:
    """Lit un fichier label YOLO (boîtes « cls cx cy bw bh » ou polygones) en pixels."""
    polys, classes = [], []
    if Path(path).is_file():
        for line in Path(path).read_text().strip().splitlines():
            vals = line.split()
            if len(vals) < 5:
                continue
            c, coords = int(float(vals[0])), np.array(vals[1:], dtype=np.float32)
            if len(coords) == 4:  # boîte normalisée → rectangle
                cx, cy, bw, bh = coords
                coords = np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy - bh / 2,
                                   cx + bw / 2, cy + bh / 2, cx - bw / 2, cy + bh / 2], np.float32)
            polys.append((coords.reshape(-1, 2) * np.array([w, h], np.float32)).astype(np.float32))
            classes.append(c)
    return polys, np.array(classes, dtype=np.int64)


def write_data_yaml(dataset_dir: Path, class_names: list[str] = CLASS_NAMES) -> Path:
    data = {"path": Path(dataset_dir).resolve().as_posix(), "train": "images/train", "val": "images/val",
            "test": "images/test", "nc": len(class_names), "names": {i: n for i, n in enumerate(class_names)}}
    path = Path(dataset_dir) / "data.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Pipeline de préparation
# --------------------------------------------------------------------------- #
def _signature(cfg: Config, acq: dict) -> dict:
    ids = ",".join(map(str, sorted(acq["image_ids"])))
    return {"source": acq["source"], "n_ids": len(acq["image_ids"]),
            "ids_md5": hashlib.md5(ids.encode()).hexdigest(), "max_side": cfg.max_image_side,
            "min_area": cfg.min_object_area_px, "val": cfg.val_ratio, "test": cfg.test_ratio,
            "seed": cfg.seed, "dedup": cfg.dedup_hamming, "version": 3}


def prepare_dataset(cfg: Config, acq: dict, force: bool = False) -> dict[str, Any]:
    """Nettoie, harmonise, découpe et exporte le jeu de données. Idempotent (cache)."""
    out = cfg.dataset_dir
    marker = out / "prepared.json"
    sig = _signature(cfg, acq)
    if not force and marker.is_file() and json.loads(marker.read_text(encoding="utf-8")) == sig:
        log.info("Jeu préparé déjà à jour : %s", out)
        return load_prepared(cfg)
    if out.exists():
        shutil.rmtree(out)
    staging = out / "_staging"
    staging.mkdir(parents=True)

    coco = json.loads(Path(acq["annotations"]).read_text(encoding="utf-8"))
    cats = {c["id"]: c for c in coco["categories"]}
    anns_by_img: dict[int, list] = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[a["image_id"]].append(a)
    keep_ids = set(acq["image_ids"])
    report: Counter = Counter()
    records, objects = [], []
    seen_md5: set[str] = set()
    bits_list = []
    for info in coco["images"]:
        if info["id"] not in keep_ids:
            continue
        report["images_candidates"] += 1
        path = Path(acq["images_dir"]) / info["file_name"]
        try:
            img = load_image(path)
        except ImageLoadError:
            report["rejet_image_corrompue_ou_absente"] += 1
            continue
        H, W = img.shape[:2]
        aw, ah = info["width"], info["height"]
        if abs(math.log((W / H) / (aw / ah))) > 0.05:
            # Rotation EXIF incohérente avec les annotations → image écartée
            report["rejet_orientation_incoherente"] += 1
            continue
        md5 = hashlib.md5(img.tobytes()).hexdigest()
        if md5 in seen_md5:
            report["rejet_doublon_exact"] += 1
            continue
        s = min(1.0, cfg.max_image_side / max(W, H))
        if s < 1.0:
            img = cv2.resize(img, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        fx, fy = w / aw, h / ah
        polys, classes, src_cats = [], [], []
        for a in anns_by_img.get(info["id"], []):
            cat = cats[a["category_id"]]
            cname = map_category(cat["name"], cat.get("supercategory", ""))
            if cname is None:
                report["annotation_label_non_mappe"] += 1
                continue
            seg = a.get("segmentation")
            if not isinstance(seg, list) or not seg:
                report["annotation_sans_polygone"] += 1
                continue
            parts = [np.asarray(p, dtype=np.float32).reshape(-1, 2) for p in seg if len(p) >= 6]
            if not parts:
                report["annotation_polygone_degenere"] += 1
                continue
            if len(parts) > 1:
                report["annotation_multi_parties_(plus_grande_gardee)"] += 1
            poly = max(parts, key=polygon_area) * np.array([fx, fy], np.float32)
            poly[:, 0] = np.clip(poly[:, 0], 0, w - 1)
            poly[:, 1] = np.clip(poly[:, 1], 0, h - 1)
            if polygon_area(poly) < cfg.min_object_area_px:
                report["annotation_trop_petite"] += 1
                continue
            polys.append(poly)
            classes.append(CLASS_NAMES.index(cname))
            src_cats.append((cat["name"], cat.get("supercategory", "")))
        if not polys:
            report["rejet_sans_annotation_valide"] += 1
            continue
        seen_md5.add(md5)
        fname = f"{acq['source']}_{int(info['id']):05d}.jpg"
        save_image(staging / fname, img, quality=95)
        bits_list.append(dhash_bits(img))
        cls_arr = np.array(classes)
        records.append({"file_name": fname, "source_file": info["file_name"], "width": w, "height": h,
                        "orig_width": aw, "orig_height": ah, "n_objects": len(polys), "md5": md5,
                        "dominant_class": CLASS_NAMES[int(np.bincount(cls_arr).argmax())],
                        "background": info.get("background", "")})
        for poly, c, (cn, sc) in zip(polys, classes, src_cats):
            x0, y0 = poly.min(0)
            x1, y1 = poly.max(0)
            area = polygon_area(poly)
            objects.append({"file_name": fname, "class_id": c, "class_name": CLASS_NAMES[c],
                            "source_category": cn, "source_supercategory": sc,
                            "x0": float(x0), "y0": float(y0), "x1": float(x1), "y1": float(y1),
                            "bw": float(x1 - x0), "bh": float(y1 - y0), "area": area,
                            "rel_area": area / (w * h), "size": size_bucket(area / (w * h)),
                            "img_w": w, "img_h": h, "n_vertices": len(poly),
                            "polygon": json.dumps(np.round(poly, 1).reshape(-1).tolist())})
        report["images_retenues"] += 1
        report["objets_retenus"] += len(polys)
    if not records:
        raise RuntimeError("Aucune image valide après nettoyage : vérifiez la source de données.")

    images_df = pd.DataFrame(records)
    objects_df = pd.DataFrame(objects)
    images_df["group"] = group_near_duplicates(np.stack(bits_list), cfg.dedup_hamming)
    report["groupes_quasi_doublons"] = int((images_df.group.value_counts() > 1).sum())
    images_df["split"] = split_dataset(images_df, cfg.val_ratio, cfg.test_ratio, cfg.seed)
    objects_df = objects_df.merge(images_df[["file_name", "split"]], on="file_name")

    # Export vers la structure YOLO + masques
    for s in SPLITS:
        for sub in ("images", "labels", "masks"):
            (out / sub / s).mkdir(parents=True, exist_ok=True)
    for row in images_df.itertuples():
        stem = Path(row.file_name).stem
        shutil.move(str(staging / row.file_name), str(out / "images" / row.split / row.file_name))
        objs = objects_df[objects_df.file_name == row.file_name]
        polys = [np.array(json.loads(p), np.float32).reshape(-1, 2) for p in objs.polygon]
        lines = [polygon_to_yolo_line(c, p, row.width, row.height) for c, p in zip(objs.class_id, polys)]
        (out / "labels" / row.split / f"{stem}.txt").write_text("\n".join(lines) + "\n")
        sample = Sample(np.zeros((row.height, row.width, 3), np.uint8), polys, objs.class_id.to_numpy())
        ok, buf = cv2.imencode(".png", sample.semantic_mask())
        buf.tofile(str(out / "masks" / row.split / f"{stem}.png"))
    shutil.rmtree(staging, ignore_errors=True)

    write_data_yaml(out)
    images_df.to_csv(out / "images.csv", index=False)
    objects_df.to_csv(out / "objects.csv", index=False)
    rep = dict(report)
    rep["split_counts"] = images_df.split.value_counts().to_dict()
    rep["source"] = acq["source"]
    rep["leakage_check"] = check_no_leakage(images_df)
    save_json(rep, out / "cleaning_report.json")
    save_json(sig, marker)
    log.info("Préparation terminée : %d images, %d objets (%s)", len(images_df), len(objects_df),
             rep["split_counts"])
    return {"images": images_df, "objects": objects_df, "report": rep, "dataset_dir": out}


def load_prepared(cfg: Config) -> dict[str, Any]:
    out = cfg.dataset_dir
    rep_path = out / "cleaning_report.json"
    return {"images": pd.read_csv(out / "images.csv"), "objects": pd.read_csv(out / "objects.csv"),
            "report": json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.is_file() else {},
            "dataset_dir": out}


def is_prepared(cfg: Config) -> bool:
    return (cfg.dataset_dir / "prepared.json").is_file() and (cfg.dataset_dir / "data.yaml").is_file()


def list_split_images(dataset_dir: Path, split: str) -> list[Path]:
    d = Path(dataset_dir) / "images" / split
    return sorted(p for p in d.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")) if d.is_dir() else []


def load_sample(dataset_dir: Path, split: str, file_name: str) -> Sample:
    """Charge une image préparée et sa vérité terrain."""
    img = load_image(Path(dataset_dir) / "images" / split / file_name)
    stem = Path(file_name).stem
    polys, cls = read_yolo_label(Path(dataset_dir) / "labels" / split / f"{stem}.txt", img.shape[1], img.shape[0])
    return Sample(img, polys, cls, image_id=stem)


def load_samples(dataset_dir: Path, split: str = "test", max_n: int | None = None, seed: int = 0) -> list[Sample]:
    """Charge les images d'un split avec leur vérité terrain (polygones en pixels)."""
    paths = list_split_images(dataset_dir, split)
    if max_n and len(paths) > max_n:
        rng = np.random.default_rng(seed)
        paths = sorted(rng.choice(paths, size=max_n, replace=False).tolist())
    samples = []
    for p in paths:
        img = load_image(p)
        polys, cls = read_yolo_label(Path(dataset_dir) / "labels" / split / f"{Path(p).stem}.txt",
                                     img.shape[1], img.shape[0])
        samples.append(Sample(img, polys, cls, image_id=Path(p).stem))
    return samples
