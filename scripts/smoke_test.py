"""Test à blanc ultra-rapide de tout le pipeline (≈ 30 s sur CPU).

4 images synthétiques · 1 epoch par modèle · évaluation + robustesse sur 1 image · chargement CPU.
Objectif : détecter toute erreur de syntaxe, d'import ou de dimensions AVANT un long entraînement GPU.

    python scripts/smoke_test.py            # pipeline src/
    python scripts/smoke_test.py --notebook # + exécution complète du notebook en mode smoke
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")


def clean(cfg) -> None:
    for d in (cfg.models_dir, cfg.outputs_dir, cfg.dataset_dir, cfg.raw_dir / "synthetic_smoke"):
        shutil.rmtree(d, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--notebook", action="store_true", help="exécute aussi notebooks/ecovision_ai.ipynb (mode smoke)")
    ap.add_argument("--keep", action="store_true", help="ne pas effacer les artefacts smoke précédents")
    a = ap.parse_args()

    from src.config import get_config
    from src.evaluate import run_evaluation
    from src.inference import load_all_predictors
    from src.train import run_training

    cfg = get_config("smoke")
    if not a.keep:
        clean(cfg)
    t0 = time.time()
    print("▶ 1/3 Entraînement à blanc (4 images synthétiques, 1 epoch, CPU)")
    run_training(cfg, device="cpu")
    print("▶ 2/3 Évaluation + robustesse (CPU)")
    out = run_evaluation(cfg, robustness=True, verbose=False)
    assert len(out["comparison"]) == 4, "les 4 modèles doivent être évalués"
    print(out["comparison"][["model", "map50", "f1", "fg_iou", "latency_ms"]].to_string(index=False))
    print("▶ 3/3 Rechargement des poids sur CPU")
    preds = load_all_predictors(cfg, verbose=True)
    assert set(preds) == {"baseline_opencv", "yolo_det", "yolo_seg", "seg_torch"}

    if a.notebook:
        print("▶ Exécution du notebook en mode smoke…")
        env = {**os.environ, "ECOVISION_MODE": "smoke"}
        env.pop("MPLBACKEND", None)
        nb = ROOT / "notebooks" / "ecovision_ai.ipynb"
        res = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", str(nb),
                              "--output", str(ROOT / "outputs" / "smoke" / "ecovision_ai_smoke.ipynb"),
                              "--ExecutePreprocessor.timeout=1200"], env=env, cwd=nb.parent)
        if res.returncode != 0:
            print("❌ Échec de l'exécution du notebook")
            return 1
    print(f"✅ Test à blanc réussi en {time.time() - t0:.0f} s — aucune erreur de syntaxe, d'import ou de dimensions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
