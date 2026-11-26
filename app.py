"""EcoVision AI — démonstrateur interactif (Streamlit), inférence 100 % CPU.

Lancement :  streamlit run app.py

* charger une image (ou choisir un exemple / une image de test) ;
* choisir le modèle, le seuil de confiance et le seuil IoU (NMS) ;
* simuler une condition visuelle dégradée (faible lumière, flou, bruit, occlusion...) ;
* visualiser boîtes / masques, comptage par catégorie, scores et surface couverte.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CLASS_NAMES, CLASS_SHORT_FR, EXAMPLES_DIR, MODEL_DISPLAY_NAMES, get_config  # noqa: E402
from src.data_preparation import list_split_images  # noqa: E402
from src.inference import available_models, load_predictor  # noqa: E402
from src.postprocessing import summarize_prediction  # noqa: E402
from src.robustness import PERTURBATIONS, SEVERITY_NAMES, perturb_image  # noqa: E402
from src.utils import ImageLoadError, bgr2rgb, decode_image_bytes, load_image  # noqa: E402
from src.visualization import draw_prediction  # noqa: E402

st.set_page_config(page_title="EcoVision AI", page_icon="♻️", layout="wide")
CFG = get_config(os.environ.get("ECOVISION_MODE", "quick"))


@st.cache_resource(show_spinner="Chargement du modèle sur CPU…")
def get_predictor(key: str, mtime: float):  # mtime : invalide le cache si les poids changent
    return load_predictor(key, CFG)


def list_examples(max_test: int = 25) -> dict[str, Path]:
    ex = {f"Exemple · {p.stem}": p for p in sorted(EXAMPLES_DIR.glob("*.jpg"))}
    for p in list_split_images(CFG.dataset_dir, "test")[:max_test]:
        ex[f"Test · {p.stem}"] = p
    return ex


def read_input(uploaded, example_path: Path | None) -> np.ndarray | None:
    try:
        if uploaded is not None:
            return decode_image_bytes(uploaded.getvalue())
        if example_path is not None:
            return load_image(example_path)
    except ImageLoadError as exc:
        st.error(f"Image invalide : {exc}")
    return None


def sidebar() -> dict:
    st.sidebar.title("♻️ EcoVision AI")
    st.sidebar.caption("Détection & segmentation de déchets — inférence CPU")
    models = available_models(CFG)
    keys = list(models)
    default = next((k for k in ("yolo_seg", "yolo_det", "seg_torch") if k in keys), keys[0])
    key = st.sidebar.selectbox("Modèle", keys, index=keys.index(default), format_func=lambda k: MODEL_DISPLAY_NAMES[k],
                               key="model")
    if len(keys) == 1:
        st.sidebar.info("Aucun poids entraîné trouvé dans `models/` : seule la baseline OpenCV est disponible. "
                        "Lancez `python -m src.train` pour entraîner les modèles.")
    conf = st.sidebar.slider("Seuil de confiance", 0.0, 1.0, float(CFG.conf_threshold), 0.01, key="conf")
    iou = st.sidebar.slider("Seuil IoU (NMS, YOLO)", 0.1, 0.95, float(CFG.nms_iou), 0.05,
                            disabled=not key.startswith("yolo"))
    st.sidebar.markdown("**Affichage**")
    show_boxes = st.sidebar.checkbox("Boîtes englobantes", True)
    show_masks = st.sidebar.checkbox("Masques", True)
    show_labels = st.sidebar.checkbox("Étiquettes", True)
    st.sidebar.markdown("**Test de robustesse**")
    pert_opts = ["none"] + list(PERTURBATIONS)
    pert = st.sidebar.selectbox("Condition visuelle simulée", pert_opts,
                                format_func=lambda k: "Aucune (image d'origine)" if k == "none" else PERTURBATIONS[k].label_fr,
                                key="perturbation")
    sev = st.sidebar.radio("Sévérité", [0, 1], format_func=lambda i: SEVERITY_NAMES[i], horizontal=True,
                           disabled=pert == "none")
    return {"key": key, "path": models[key], "conf": conf, "iou": iou, "boxes": show_boxes, "masks": show_masks,
            "labels": show_labels, "pert": pert, "sev": sev}


def detection_tab(opts: dict) -> None:
    c1, c2 = st.columns([2, 1])
    uploaded = c1.file_uploader("Charger une image (JPG / PNG)", type=["jpg", "jpeg", "png", "bmp", "webp"])
    examples = list_examples()
    choice = c2.selectbox("…ou choisir un exemple", ["—"] + list(examples), key="example")
    image = read_input(uploaded, examples.get(choice))
    if image is None:
        st.info("Chargez une image ou sélectionnez un exemple pour lancer la détection.")
        return
    if opts["pert"] != "none":
        image = perturb_image(image, opts["pert"], opts["sev"])
    path = opts["path"]
    predictor = get_predictor(opts["key"], path.stat().st_mtime if path and path.is_file() else 0.0)
    kwargs = {"nms_iou": opts["iou"]} if opts["key"].startswith("yolo") else {}
    pred = predictor.predict(image, conf=opts["conf"], **kwargs)
    table, stats = summarize_prediction(pred, CLASS_NAMES)

    left, right = st.columns(2)
    left.image(bgr2rgb(image), caption="Image analysée" + ("" if opts["pert"] == "none" else
                                                          f" — {PERTURBATIONS[opts['pert']].label_fr}"), width="stretch")
    right.image(draw_prediction(image, pred, opts["boxes"], opts["masks"], opts["labels"]),
                caption=f"Prédiction — {MODEL_DISPLAY_NAMES[opts['key']]}", width="stretch")

    m = st.columns(4)
    m[0].metric("Déchets détectés", stats["n_objets"])
    m[1].metric("Score moyen", f"{stats['score_moyen']:.2f}" if stats["n_objets"] else "—")
    surf = stats["surface_couverte_%"]
    m[2].metric("Surface couverte", f"{surf:.1f} %" if surf is not None else "n/a (boîtes)")
    m[3].metric("Temps d'inférence (CPU)", f"{stats['inference_ms']:.0f} ms")

    if stats["n_objets"] == 0:
        st.warning("Aucun déchet détecté avec ce seuil de confiance. Essayez de baisser le seuil ou de changer de modèle.")
        return
    st.subheader("Résumé par catégorie")
    t1, t2 = st.columns([3, 2])
    shown = table[["catégorie", "nombre", "score_moyen", "score_max", "surface_%"]]
    t1.dataframe(shown.style.format({"score_moyen": "{:.2f}", "score_max": "{:.2f}", "surface_%": "{:.2f}"},
                                    na_rep="—"), hide_index=True, width="stretch")
    t2.bar_chart(table.set_index("catégorie")["nombre"], height=260)
    with st.expander("Détail des détections"):
        st.dataframe(pd.DataFrame({
            "catégorie": [CLASS_SHORT_FR[CLASS_NAMES[c]] for c in pred.classes],
            "score": np.round(pred.scores, 3),
            "x0": pred.boxes[:, 0].round(0), "y0": pred.boxes[:, 1].round(0),
            "x1": pred.boxes[:, 2].round(0), "y1": pred.boxes[:, 3].round(0)}), hide_index=True, width="stretch")


def results_tab() -> None:
    md, fd = CFG.metrics_dir, CFG.figures_dir
    comp = md / "comparison.csv"
    if not comp.is_file():
        st.info("Aucun résultat d'évaluation : exécutez le notebook ou `python -m src.evaluate`.")
        return
    df = pd.read_csv(comp)
    cols = [c for c in ("nom", "map50", "map50_95", "precision", "recall", "f1", "fg_iou", "fg_dice", "latency_ms") if c in df]
    st.subheader("Comparaison des modèles (jeu de test)")
    st.dataframe(df[cols].style.format(precision=3, na_rep="—"), hide_index=True, width="stretch")
    rob = md / "resilience.csv"
    if rob.is_file():
        st.subheader("Classement de robustesse")
        st.dataframe(pd.read_csv(rob).style.format(precision=3, na_rep="—"), hide_index=True, width="stretch")
    for name, title in (("model_comparison", "Comparaison"), ("robustness_heatmap", "Robustesse"),
                        ("gt_vs_pred", "Vérité terrain vs prédictions")):
        p = fd / f"{name}.png"
        if p.is_file():
            st.image(str(p), caption=title, width="stretch")


def about_tab() -> None:
    st.markdown(
        """
**EcoVision AI** compare quatre approches de vision par ordinateur pour localiser et délimiter les déchets :

| Modèle | Sortie | Rôle |
|---|---|---|
| Baseline OpenCV | contours (HSV + distance couleur au fond) | référence rapide sans apprentissage |
| YOLO détection | boîtes + scores | localisation temps réel |
| YOLO-seg | boîtes + masques d'instances | forme et surface de chaque déchet |
| U-Net / DeepLabV3 (PyTorch) | masque sémantique pixel à pixel | segmentation pure |

Classes : plastique · bouteille/canette · papier/carton · métal/verre · divers (harmonisées depuis TACO).
Les modèles sont entraînés sur GPU (`python -m src.train`) puis rechargés **sur CPU** ici.
"""
    )


def main() -> None:
    opts = sidebar()
    st.title("♻️ EcoVision AI — détection et segmentation de déchets")
    tab1, tab2, tab3 = st.tabs(["🔍 Détection", "📊 Résultats des modèles", "ℹ️ À propos"])
    with tab1:
        detection_tab(opts)
    with tab2:
        results_tab()
    with tab3:
        about_tab()


main()
