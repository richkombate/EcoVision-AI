"""Phase 2 (TDSP) — Analyse exploratoire approfondie (EDA) des images et annotations.

Statistiques et figures : répartition des classes / déséquilibre, résolutions et ratios,
taille relative des objets (small/medium/large), position spatiale, co-occurrences,
propriétés visuelles OpenCV (luminosité, contraste, saturation, colorfulness, teinte
dominante, netteté par variance du Laplacien), couleur et contraste objet/fond par classe.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import CLASS_COLORS_RGB, CLASS_NAMES, CLASS_SHORT_FR, SIZE_THRESHOLDS
from .structures import rasterize_polygon
from .utils import load_image

PALETTE = {n: np.array(CLASS_COLORS_RGB[n]) / 255 for n in CLASS_NAMES}
SHORT_PALETTE = {CLASS_SHORT_FR[n]: PALETTE[n] for n in CLASS_NAMES}
BLUR_THRESHOLD = 100.0  # variance du Laplacien (image ramenée à 512 px) en dessous = floue
DARK_THRESHOLD = 70.0
BRIGHT_THRESHOLD = 190.0


def _img_path(dataset_dir: Path, row) -> Path:
    return Path(dataset_dir) / "images" / row["split"] / row["file_name"]


# --------------------------------------------------------------------------- #
# Vue d'ensemble & classes
# --------------------------------------------------------------------------- #
def dataset_overview(images: pd.DataFrame, objects: pd.DataFrame) -> pd.DataFrame:
    counts = objects.class_name.value_counts()
    rows = {
        "Images retenues": len(images),
        "Objets annotés": len(objects),
        "Objets / image (moyenne)": round(images.n_objects.mean(), 2),
        "Objets / image (médiane / max)": f"{images.n_objects.median():.0f} / {images.n_objects.max()}",
        "Classes cibles présentes": f"{objects.class_name.nunique()} / {len(CLASS_NAMES)}",
        "Catégories source distinctes": objects.source_category.nunique(),
        "Résolution médiane (L×H)": f"{images.width.median():.0f} × {images.height.median():.0f}",
        "Ratio de déséquilibre (max/min)": round(counts.max() / max(counts.min(), 1), 2),
        "Part de petits objets (%)": round(100 * (objects["size"] == "small").mean(), 1),
        "Répartition train/val/test": " / ".join(str((images.split == s).sum()) for s in ("train", "val", "test")),
    }
    return pd.DataFrame({"indicateur": list(rows), "valeur": [str(v) for v in rows.values()]})


def class_distribution(objects: pd.DataFrame) -> pd.DataFrame:
    df = objects.groupby("class_name").agg(objets=("file_name", "size"), images=("file_name", "nunique"),
                                           aire_rel_mediane=("rel_area", "median")).reindex(CLASS_NAMES).fillna(0)
    df["part_%"] = 100 * df.objets / max(df.objets.sum(), 1)
    df.index = [CLASS_SHORT_FR[c] for c in df.index]
    return df.round(4)


def plot_class_distribution(objects: pd.DataFrame) -> plt.Figure:
    dist = class_distribution(objects)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    colors = [SHORT_PALETTE[c] for c in dist.index]
    axes[0].bar(dist.index, dist.objets, color=colors)
    for i, (v, p) in enumerate(zip(dist.objets, dist["part_%"])):
        axes[0].text(i, v, f"{int(v)}\n({p:.1f}%)", ha="center", va="bottom", fontsize=8)
    ratio = dist.objets.max() / max(dist.objets[dist.objets > 0].min(), 1) if (dist.objets > 0).any() else 0
    axes[0].set_title(f"Nombre d'objets par classe (déséquilibre max/min = {ratio:.1f}×)")
    axes[1].bar(dist.index, dist.images, color=colors)
    axes[1].set_title("Nombre d'images contenant la classe")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
        ax.margins(y=0.18)
    fig.tight_layout()
    return fig


def plot_split_distribution(objects: pd.DataFrame) -> plt.Figure:
    ct = pd.crosstab(objects.split, objects.class_name, normalize="index").reindex(
        index=[s for s in ("train", "val", "test") if s in set(objects.split)], columns=CLASS_NAMES).fillna(0)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    left = np.zeros(len(ct))
    for c in CLASS_NAMES:
        ax.barh(ct.index, ct[c], left=left, color=PALETTE[c], label=CLASS_SHORT_FR[c])
        left += ct[c].to_numpy()
    ax.set_xlim(0, 1)
    ax.set_title("Proportion des classes par split (contrôle de la stratification)")
    ax.legend(ncol=5, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.45), frameon=False)
    fig.tight_layout()
    return fig


def plot_source_categories(objects: pd.DataFrame, top: int = 20) -> plt.Figure:
    vc = objects.groupby(["source_category", "class_name"]).size().sort_values(ascending=False).head(top)
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(vc) + 1.2))
    labels = [f"{a}" for a, _ in vc.index]
    ax.barh(labels[::-1], vc.values[::-1], color=[PALETTE[b] for _, b in vc.index][::-1])
    ax.set_title(f"Top {len(vc)} catégories source (couleur = classe cible harmonisée)")
    ax.set_xlabel("nombre d'objets")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=PALETTE[n], label=CLASS_SHORT_FR[n]) for n in CLASS_NAMES], fontsize=8)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Géométrie : résolutions, tailles d'objets, positions
# --------------------------------------------------------------------------- #
def plot_resolutions(images: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].scatter(images.orig_width, images.orig_height, s=10, alpha=0.5, label="d'origine")
    axes[0].scatter(images.width, images.height, s=10, alpha=0.5, label="après préparation")
    axes[0].set(xlabel="largeur (px)", ylabel="hauteur (px)", title="Résolutions des images")
    axes[0].legend(fontsize=8)
    ar = images.width / images.height
    sns.histplot(ar, bins=30, ax=axes[1], color="#0072B2")
    for v, t in ((3 / 4, "3:4"), (1, "1:1"), (4 / 3, "4:3"), (16 / 9, "16:9")):
        axes[1].axvline(v, ls="--", c="gray", lw=0.8)
        axes[1].text(v, axes[1].get_ylim()[1] * 0.95, t, fontsize=7, ha="center")
    axes[1].set(title="Ratios d'aspect (L/H)", xlabel="ratio")
    sns.histplot(images.n_objects, discrete=True, ax=axes[2], color="#009E73")
    axes[2].set(title="Nombre d'objets par image", xlabel="objets")
    fig.tight_layout()
    return fig


def plot_object_sizes(objects: pd.DataFrame) -> plt.Figure:
    d = objects.assign(classe=objects.class_name.map(CLASS_SHORT_FR), log_area=np.log10(objects.rel_area.clip(1e-6)),
                       bbox_ratio=np.log2((objects.bw / objects.bh.clip(1e-6)).clip(1e-3)))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    sns.boxplot(data=d, x="log_area", y="classe", hue="classe", palette=SHORT_PALETTE, ax=axes[0], legend=False,
                order=[CLASS_SHORT_FR[c] for c in CLASS_NAMES if CLASS_SHORT_FR[c] in set(d.classe)])
    for t, lab in zip(SIZE_THRESHOLDS, ("small|medium", "medium|large")):
        axes[0].axvline(np.log10(t), ls="--", c="k", lw=0.8)
        axes[0].text(np.log10(t), 0.01, lab, fontsize=7, ha="center", transform=axes[0].get_xaxis_transform(),
                     bbox=dict(fc="white", ec="none", alpha=0.8))
    axes[0].set(xlabel="log10(aire objet / aire image)", ylabel="", title="Taille relative des objets")
    share = pd.crosstab(d.classe, d["size"], normalize="index").reindex(columns=["small", "medium", "large"]).fillna(0)
    share.plot.barh(stacked=True, ax=axes[1], color=["#D55E00", "#E69F00", "#009E73"])
    axes[1].set(title="Répartition small / medium / large par classe", xlabel="proportion", ylabel="")
    axes[1].legend(fontsize=8, loc="lower right")
    sns.histplot(d.bbox_ratio, bins=40, ax=axes[2], color="#CC79A7")
    axes[2].set(title="Ratio largeur/hauteur des boîtes (log2)", xlabel="log2(l/h)  (0 = carré)")
    fig.tight_layout()
    return fig


def plot_spatial_heatmap(objects: pd.DataFrame, bins: int = 20) -> plt.Figure:
    cx = ((objects.x0 + objects.x1) / 2 / objects.img_w).clip(0, 1)
    cy = ((objects.y0 + objects.y1) / 2 / objects.img_h).clip(0, 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    h = axes[0].hist2d(cx, cy, bins=bins, range=[[0, 1], [0, 1]], cmap="magma")
    axes[0].invert_yaxis()
    fig.colorbar(h[3], ax=axes[0])
    axes[0].set(title="Position des centres d'objets (normalisée)", xlabel="x", ylabel="y")
    co = cooccurrence_matrix(objects)
    sns.heatmap(co, annot=True, fmt="d", cmap="Greens", ax=axes[1])
    axes[1].set_title("Co-occurrence des classes (nb d'images)")
    fig.tight_layout()
    return fig


def cooccurrence_matrix(objects: pd.DataFrame) -> pd.DataFrame:
    pres = pd.crosstab(objects.file_name, objects.class_name).reindex(columns=CLASS_NAMES).fillna(0).gt(0).astype(int)
    co = pres.T @ pres
    co.index = co.columns = [CLASS_SHORT_FR[c] for c in CLASS_NAMES]
    return co


# --------------------------------------------------------------------------- #
# Propriétés visuelles (OpenCV / NumPy)
# --------------------------------------------------------------------------- #
def colorfulness(image_bgr: np.ndarray) -> float:
    """Métrique de Hasler & Süsstrunk (2003)."""
    b, g, r = cv2.split(image_bgr.astype(np.float32))
    rg, yb = r - g, 0.5 * (r + g) - b
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def image_quality(image_bgr: np.ndarray) -> dict[str, float]:
    h, w = image_bgr.shape[:2]
    s = 512 / max(h, w)
    img = cv2.resize(image_bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hue_hist = np.bincount(hsv[..., 0].reshape(-1), weights=hsv[..., 1].reshape(-1).astype(np.float64), minlength=180)
    return {
        "luminosite": float(hsv[..., 2].mean()),
        "contraste": float(gray.std()),
        "saturation": float(hsv[..., 1].mean()),
        "colorfulness": colorfulness(img),
        "teinte_dominante": float(np.argmax(np.convolve(hue_hist, np.ones(9) / 9, mode="same")) * 2),  # degrés
        "nettete_laplacien": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "pct_surexpose": float(100 * (gray >= 250).mean()),
        "pct_sousexpose": float(100 * (gray <= 5).mean()),
    }


def compute_image_quality(dataset_dir: Path, images: pd.DataFrame, max_n: int | None = None,
                          seed: int = 0) -> pd.DataFrame:
    df = images if not max_n or len(images) <= max_n else images.sample(max_n, random_state=seed)
    rows = []
    for _, r in df.iterrows():
        q = image_quality(load_image(_img_path(dataset_dir, r)))
        rows.append({"file_name": r["file_name"], "split": r["split"], "dominant_class": r["dominant_class"], **q})
    q = pd.DataFrame(rows)
    q["floue"] = q.nettete_laplacien < BLUR_THRESHOLD
    q["sombre"] = q.luminosite < DARK_THRESHOLD
    q["claire"] = q.luminosite > BRIGHT_THRESHOLD
    return q


def plot_image_quality(q: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.5))
    specs = [("luminosite", "Luminosité moyenne (V, HSV)", [DARK_THRESHOLD, BRIGHT_THRESHOLD], False),
             ("contraste", "Contraste (écart-type niveaux de gris)", [], False),
             ("saturation", "Saturation moyenne (S, HSV)", [], False),
             ("colorfulness", "Colorfulness (Hasler-Süsstrunk)", [], False),
             ("nettete_laplacien", "Netteté : variance du Laplacien (log)", [BLUR_THRESHOLD], True)]
    for ax, (col, title, lines, logx) in zip(axes.ravel(), specs):
        sns.histplot(q[col], bins=30, ax=ax, log_scale=logx, color="#0072B2")
        for v in lines:
            ax.axvline(v, ls="--", c="#D55E00")
        ax.set(title=title, xlabel="")
    ax = axes.ravel()[5]
    hues = q.teinte_dominante.to_numpy()
    counts, edges = np.histogram(hues, bins=18, range=(0, 360))
    centers = (edges[:-1] + edges[1:]) / 2
    colors = [cv2.cvtColor(np.uint8([[[c / 2, 200, 220]]]), cv2.COLOR_HSV2RGB)[0, 0] / 255 for c in centers]
    ax.bar(centers, counts, width=18, color=colors, edgecolor="k", lw=0.3)
    ax.set(title="Dominance chromatique (teinte dominante, °)", xlabel="teinte (°)")
    fig.suptitle(f"Propriétés visuelles ({len(q)} images) — floues : {q.floue.mean():.0%}, sombres : "
                 f"{q.sombre.mean():.0%}, très claires : {q.claire.mean():.0%}", fontweight="bold")
    fig.tight_layout()
    return fig


def plot_quality_correlation(q: pd.DataFrame) -> plt.Figure:
    cols = ["luminosite", "contraste", "saturation", "colorfulness", "nettete_laplacien", "pct_surexpose"]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(q[cols].corr(method="spearman"), annot=True, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Corrélations (Spearman) entre propriétés visuelles")
    fig.tight_layout()
    return fig


def object_color_stats(dataset_dir: Path, images: pd.DataFrame, objects: pd.DataFrame,
                       max_images: int | None = 150, seed: int = 0) -> pd.DataFrame:
    """Couleur moyenne (HSV) de chaque objet et contraste ΔE (LAB) avec un anneau de fond autour."""
    imgs = images if not max_images or len(images) <= max_images else images.sample(max_images, random_state=seed)
    rows = []
    for _, r in imgs.iterrows():
        img = load_image(_img_path(dataset_dir, r))
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        for _, o in objects[objects.file_name == r["file_name"]].iterrows():
            poly = np.array(json.loads(o["polygon"]), np.float32).reshape(-1, 2)
            m = rasterize_polygon(poly, img.shape[:2])
            if m.sum() < 10:
                continue
            k = max(3, int(0.15 * np.sqrt(m.sum())) | 1)
            ring = cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool) & ~m
            de = float(np.linalg.norm(lab[m].mean(0) - lab[ring].mean(0))) if ring.any() else np.nan
            hv = hsv[m]
            rows.append({"class_name": o["class_name"], "classe": CLASS_SHORT_FR[o["class_name"]],
                         "teinte": float(np.median(hv[:, 0]) * 2), "saturation": float(hv[:, 1].mean()),
                         "valeur": float(hv[:, 2].mean()), "contraste_dE": de, "size": o["size"]})
    return pd.DataFrame(rows)


def plot_object_colors(oc: pd.DataFrame) -> plt.Figure:
    order = [CLASS_SHORT_FR[c] for c in CLASS_NAMES if CLASS_SHORT_FR[c] in set(oc.classe)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for ax, col, title in zip(axes, ("saturation", "valeur", "contraste_dE"),
                              ("Saturation des objets", "Luminosité des objets", "Contraste objet / fond (ΔE LAB)")):
        sns.boxplot(data=oc, x="classe", y=col, hue="classe", order=order, palette=SHORT_PALETTE, ax=ax, legend=False)
        ax.set(title=title, xlabel="")
        ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Synthèse automatique
# --------------------------------------------------------------------------- #
def auto_insights(images: pd.DataFrame, objects: pd.DataFrame, quality: pd.DataFrame | None = None,
                  obj_colors: pd.DataFrame | None = None) -> list[str]:
    """Observations chiffrées générées automatiquement à partir des données réelles."""
    out = []
    vc = objects.class_name.value_counts()
    out.append(f"Classe majoritaire : {CLASS_SHORT_FR[vc.index[0]]} ({vc.iloc[0] / vc.sum():.0%} des objets) ; "
               f"minoritaire : {CLASS_SHORT_FR[vc.index[-1]]} ({vc.iloc[-1] / vc.sum():.0%}). "
               f"Ratio de déséquilibre {vc.max() / max(vc.min(), 1):.1f}× → suivre l'AP par classe, pas seulement la mAP.")
    small = (objects["size"] == "small").mean()
    out.append(f"{small:.0%} des objets sont « petits » (< 32² px équivalent 640 px) : "
               + ("défi majeur pour la détection (augmenter imgsz, tuiles/SAHI)." if small > 0.3
                  else "proportion modérée, imgsz 640 suffisant en première approche."))
    out.append(f"{images.n_objects.mean():.1f} objets par image en moyenne (max {images.n_objects.max()}) ; "
               f"{(images.n_objects == 1).mean():.0%} des images ne contiennent qu'un seul objet.")
    if quality is not None and len(quality):
        out.append(f"Netteté : {quality.floue.mean():.0%} d'images sous le seuil de flou (Laplacien < {BLUR_THRESHOLD:.0f}) ; "
                   f"éclairage : {quality.sombre.mean():.0%} sombres, {quality.claire.mean():.0%} très claires "
                   "→ justifie les augmentations luminosité/flou et les tests de robustesse.")
    if obj_colors is not None and len(obj_colors):
        low = obj_colors.groupby("classe").contraste_dE.median().sort_values()
        out.append(f"Contraste objet/fond le plus faible : {low.index[0]} (ΔE médian {low.iloc[0]:.1f}) — "
                   "classe la plus difficile pour une approche par seuillage couleur (baseline OpenCV).")
    return out


def pick_examples(images: pd.DataFrame, n: int = 8, seed: int = 0) -> pd.DataFrame:
    """Sélectionne des exemples diversifiés (au moins une image par classe dominante)."""
    rng = np.random.default_rng(seed)
    picks = []
    for c in CLASS_NAMES:
        sub = images[images.dominant_class == c]
        if len(sub):
            picks.append(sub.iloc[int(rng.integers(len(sub)))].name)
    rest = images.drop(index=picks)
    if len(picks) < n and len(rest):
        picks += list(rest.sample(min(n - len(picks), len(rest)), random_state=seed).index)
    return images.loc[picks[:n]]
