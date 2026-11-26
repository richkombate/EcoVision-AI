"""Évaluation complète sur CPU à partir des poids sauvegardés (aucun GPU requis).

Exemples ::

    python -m src.evaluate                    # profil quick, jeu de test, robustesse incluse
    python -m src.evaluate --no-robustness
    python -m src.evaluate --mode smoke

Sorties : ``outputs/metrics/*.csv|json`` et ``outputs/figures/*.png``.
"""
from __future__ import annotations

import argparse
from typing import Any, Sequence

import matplotlib

import numpy as np
import pandas as pd

from .config import Config, get_config
from .data_preparation import load_samples
from .evaluation import (best_model, compare_models, error_analysis, iou_sensitivity, per_class_table,
                         size_analysis, threshold_sensitivity)
from .inference import load_all_predictors
from .robustness import resilience_ranking, robustness_summary, run_robustness_suite
from .utils import get_logger, save_json

log = get_logger()


def run_evaluation(cfg: Config, split: str = "test", robustness: bool = True, verbose: bool = True,
                   make_figures: bool = True) -> dict[str, Any]:
    from . import visualization as viz
    import matplotlib.pyplot as plt

    cfg.make_dirs()
    predictors = load_all_predictors(cfg, verbose)
    samples = load_samples(cfg.dataset_dir, split, cfg.eval_max_images, cfg.seed)
    if not samples:
        raise RuntimeError(f"Aucune image dans le split '{split}'.")
    log.info("Évaluation sur %d images (%s) — CPU", len(samples), split)
    comparison, cache, details = compare_models(predictors, samples, cfg, verbose)
    out: dict[str, Any] = {"comparison": comparison, "per_class": per_class_table(details, samples),
                           "threshold": threshold_sensitivity(cache, samples), "iou": iou_sensitivity(details),
                           "sizes": size_analysis(cache, samples, cfg.conf_threshold)}
    out["errors"], _ = error_analysis(cache, samples, cfg.conf_threshold)

    official = {}
    for key in ("yolo_det", "yolo_seg"):
        if key in predictors:
            try:
                from .yolo_models import validate_yolo
                v = validate_yolo(cfg.model_path(key), cfg, split=split, device="cpu")
                v["per_class"].assign(model=key).to_csv(cfg.metrics_dir / f"{key}_official_per_class.csv", index=False)
                official[key] = {k: v[k] for k in v if k != "per_class"}
            except Exception as exc:  # noqa: BLE001
                log.warning("Validation ultralytics %s impossible : %s", key, exc)
    out["official_yolo"] = official

    if robustness:
        n = cfg.robustness_max_images
        rob = run_robustness_suite(predictors, samples[:n] if n else samples, cfg.conf_threshold, verbose=verbose)
        out["robustness"] = rob
        out["resilience"] = resilience_ranking(rob)

    # Sauvegardes
    md = cfg.metrics_dir
    for name in ("comparison", "per_class", "threshold", "iou", "sizes", "errors", "robustness", "resilience"):
        if name in out and isinstance(out[name], pd.DataFrame):
            out[name].to_csv(md / f"{name}.csv", index=False)
    summary = {"split": split, "n_images": len(samples), "best_model_map50": best_model(comparison, "map50"),
               "best_model_fg_iou": best_model(comparison, "fg_iou"), "official_yolo": official,
               "comparison": comparison.to_dict(orient="records")}
    if "resilience" in out and len(out["resilience"]):
        summary["most_robust_model"] = str(out["resilience"].iloc[0]["model"])
    save_json(summary, md / "evaluation_summary.json")

    if make_figures:
        fd = cfg.figures_dir
        figs = {"model_comparison": viz.plot_model_comparison(comparison),
                "per_class_ap50": viz.plot_per_class_heatmap(out["per_class"]),
                "threshold_sensitivity": viz.plot_threshold_sensitivity(out["threshold"]),
                "iou_sensitivity": viz.plot_iou_sensitivity(out["iou"]),
                "error_breakdown": viz.plot_error_breakdown(out["errors"])}
        if len(out["sizes"]):
            figs["size_recall"] = viz.plot_size_recall(out["sizes"])
        idx = list(np.linspace(0, len(samples) - 1, min(4, len(samples))).astype(int))
        figs["gt_vs_pred"] = viz.plot_gt_vs_pred(samples, cache, idx, cfg.conf_threshold)
        if robustness:
            figs["robustness_heatmap"] = viz.plot_robustness_heatmap(robustness_summary(out["robustness"]))
            figs["robustness_by_category"] = viz.plot_robustness_by_category(out["robustness"])
        for name, fig in figs.items():
            viz.save_fig(fig, fd / f"{name}.png")
            plt.close(fig)
    log.info("Résultats enregistrés dans %s", cfg.outputs_dir)
    return out


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description="EcoVision AI — évaluation CPU des modèles sauvegardés")
    p.add_argument("--mode", default=None, choices=["smoke", "quick", "full"])
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--no-robustness", action="store_true")
    p.add_argument("--max-images", type=int, default=None)
    a = p.parse_args(argv)
    cfg = get_config(a.mode, eval_max_images=a.max_images)
    return run_evaluation(cfg, a.split, robustness=not a.no_robustness)


if __name__ == "__main__":
    main()
