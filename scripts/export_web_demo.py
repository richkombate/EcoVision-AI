"""Prépare la démo web (dossier docs/) : poids YOLO entraînés → ONNX + description du modèle.

    python scripts/export_web_demo.py            # lit models/yolo_seg.pt et models/yolo_det.pt

La page docs/index.html exécute ensuite ces fichiers ONNX dans le navigateur (onnxruntime-web).
Les scores affichés sont lus dans outputs/metrics/, jamais saisis à la main.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CLASS_COLORS_RGB, CLASS_NAMES, CLASS_SHORT_FR, get_config  # noqa: E402

NAMES_FR = {"yolo_seg": "YOLO-seg (contours)", "yolo_det": "YOLO détection (cadres)"}


def export_model(weights: Path, dest: Path) -> dict:
    """Exporte en ONNX à taille d'entrée variable et renvoie la description du modèle."""
    from ultralytics import YOLO

    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / weights.name  # l'export écrit à côté des poids
        shutil.copy2(weights, copy)
        model = YOLO(str(copy))
        imgsz = int(model.overrides.get("imgsz", 640))
        names = [model.names[i] for i in range(len(model.names))]
        onnx = model.export(format="onnx", imgsz=imgsz, dynamic=True, simplify=True, device="cpu")
        shutil.copy2(onnx, dest)
    return {"file": dest.name, "bytes": dest.stat().st_size, "imgsz": imgsz, "task": model.task, "names": names}


def read_metrics(metrics_dir: Path, key: str) -> dict:
    comp = pd.read_csv(metrics_dir / "comparison.csv").set_index("model")
    per_class = pd.read_csv(metrics_dir / "per_class.csv").query("model == @key")
    sizes = pd.read_csv(metrics_dir / "sizes.csv").query("model == @key")
    row = comp.loc[key]
    return {
        "n_images": int(row["n_images"]),
        **{k: round(float(row[k]), 4) for k in ("map50", "precision", "recall", "f1")},
        "ap50": {r["class"]: round(float(r["ap50"]), 4) for _, r in per_class.iterrows()},
        "recall_by_size": {r["size"]: round(float(r["recall"]), 4) for _, r in sizes.iterrows()},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-dir", type=Path, default=ROOT / "models")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "model")
    args = ap.parse_args()
    cfg = get_config("full")
    args.out.mkdir(parents=True, exist_ok=True)

    models = {}
    for key in ("yolo_seg", "yolo_det"):
        weights = args.models_dir / f"{key}.pt"
        if not weights.is_file():
            print(f"[!] {weights} absent : modèle ignoré")
            continue
        models[key] = {"label": NAMES_FR[key], **export_model(weights, args.out / f"{key}.onnx"),
                       "metrics": read_metrics(cfg.metrics_dir, key)}
    if not models:
        raise SystemExit("Aucun poids entraîné trouvé : lancez d'abord python -m src.train")
    desc = {
        "default": next(iter(models)), "conf": cfg.conf_threshold, "iou": cfg.nms_iou,
        "max_side": cfg.max_image_side,
        "classes": {c: {"label": CLASS_SHORT_FR[c], "color": list(CLASS_COLORS_RGB[c])} for c in CLASS_NAMES},
        "models": models,
    }
    (args.out / "model.json").write_text(json.dumps(desc, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Démo web prête :", ", ".join(models))


if __name__ == "__main__":
    main()
