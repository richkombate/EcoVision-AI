"""Tests EcoVision AI — exécution : ``pytest -q``

A. Performance / qualité : métriques de détection et de segmentation sur cas connus
B. Robustesse : perturbations visuelles et suite de robustesse
C. Tests logiciels unitaires : chargement d'images, IoU/Dice, filtrage, OpenCV, données, modèles
D. Tests fonctionnels de l'interface Streamlit (AppTest)
"""
from __future__ import annotations


import cv2
import numpy as np
import pandas as pd
import pytest

from conftest import ROOT, make_scene
from src.baseline_opencv import OpenCVBaseline
from src.config import CLASS_NAMES, MODEL_DISPLAY_NAMES, NUM_CLASSES
from src.data_preparation import (check_no_leakage, dhash_bits, group_near_duplicates, load_samples, map_category,
                                  polygon_to_yolo_line, read_yolo_label, split_dataset)
from src.metrics import (average_precision, detection_metrics, dice_score, error_breakdown, mask_iou,
                         pr_vs_confidence, recall_by_size, segmentation_metrics)
from src.postprocessing import box_iou_matrix, filter_by_confidence, nms, semantic_to_instances, summarize_prediction
from src.preprocessing import SegAugmenter, clahe_enhance, hflip, letterbox, mosaic4, unletterbox
from src.robustness import (PERTURBATIONS, apply_perturbation, perturb_image, resilience_ranking,
                            robustness_summary, run_robustness_suite)
from src.structures import Prediction, Sample
from src.utils import ImageLoadError, load_image, save_image, validate_image


def perfect_prediction(s: Sample, score: float = 0.9) -> Prediction:
    return Prediction(s.boxes, np.full(len(s.classes), score), s.classes.copy(), s.shape,
                      masks=s.instance_masks(), model_name="oracle")


# =========================================================================== #
# A. Tests de performance et de qualité (métriques)
# =========================================================================== #
class TestPerformanceMetrics:
    def test_perfect_detection_gives_map_one(self, scene):
        m = detection_metrics([perfect_prediction(scene)], [scene], NUM_CLASSES)
        assert m["map50"] == pytest.approx(1.0)
        assert m["map50_95"] == pytest.approx(1.0)
        assert (m["precision"], m["recall"], m["f1"]) == (1.0, 1.0, 1.0)

    def test_no_prediction_gives_zero(self, scene):
        m = detection_metrics([Prediction.empty(scene.shape)], [scene], NUM_CLASSES)
        assert m["map50"] == 0.0 and m["recall"] == 0.0 and m["fn"] == 2

    def test_wrong_class_penalized_only_when_class_aware(self, scene):
        p = perfect_prediction(scene)
        p.classes = (p.classes + 1) % NUM_CLASSES
        assert detection_metrics([p], [scene], NUM_CLASSES)["map50"] == 0.0
        assert detection_metrics([p], [scene], NUM_CLASSES, class_agnostic=True)["map50"] == pytest.approx(1.0)

    def test_average_precision_known_value(self):
        # TP, FP, TP avec 2 objets : (51 × 1.0 + 50 × 2/3) / 101
        ap = average_precision(np.array([True, False, True]), 2)
        assert ap == pytest.approx((51 + 50 * 2 / 3) / 101, abs=1e-6)
        assert np.isnan(average_precision(np.array([], bool), 0))

    def test_shifted_box_fails_strict_iou(self, scene):
        p = perfect_prediction(scene)
        p.boxes = p.boxes + np.array([15, 0, 15, 0], np.float32)  # décalage horizontal
        m = detection_metrics([p], [scene], NUM_CLASSES)
        assert m["map_per_iou"][0] > m["map_per_iou"][-1]  # bon à IoU 0.5, mauvais à 0.95

    def test_pr_vs_confidence_recall_non_increasing(self, scene):
        p = perfect_prediction(scene)
        p.scores = np.array([0.3, 0.8], np.float32)
        df = pr_vs_confidence([p], [scene], thresholds=[0.1, 0.5, 0.9])
        assert list(df.recall) == [1.0, 0.5, 0.0]
        assert df.recall.is_monotonic_decreasing

    def test_recall_by_size_and_errors(self, scene):
        p = perfect_prediction(scene)
        df = recall_by_size([p], [scene])
        assert set(df["size"]) <= {"small", "medium", "large"} and (df.recall == 1.0).all()
        # doublon + faux positif sur le fond + mauvaise classe
        extra = Prediction(np.vstack([p.boxes, p.boxes[:1], [[290, 5, 315, 30]]]),
                           np.array([0.9, 0.9, 0.8, 0.7]), np.array([1, 0, 1, 2]), scene.shape)
        e = error_breakdown([extra], [scene]).iloc[0]
        assert e.tp == 2 and e.fp_duplicate == 1 and e.fp_background == 1 and e.fn == 0

    def test_segmentation_metrics_oracle(self, scene):
        seg = segmentation_metrics([perfect_prediction(scene)], [scene], NUM_CLASSES)
        assert seg["fg_iou"] == pytest.approx(1.0) and seg["fg_dice"] == pytest.approx(1.0)
        assert seg["miou"] == pytest.approx(1.0)

    def test_detection_only_model_has_no_mask_metrics(self, scene):
        p = Prediction(scene.boxes, [0.9, 0.9], scene.classes, scene.shape)
        assert np.isnan(segmentation_metrics([p], [scene], NUM_CLASSES)["fg_iou"])


# =========================================================================== #
# B. Tests de robustesse (environnements visuels variés)
# =========================================================================== #
class TestRobustness:
    @pytest.mark.parametrize("name", list(PERTURBATIONS))
    @pytest.mark.parametrize("severity", [0, 1])
    def test_perturbation_valid_output(self, scene, name, severity):
        level = PERTURBATIONS[name].levels[severity]
        out = apply_perturbation(scene, name, level)
        assert out.image.dtype == np.uint8 and out.image.ndim == 3
        assert len(out.polygons) == len(scene.polygons)
        if name != "rotation":
            assert out.image.shape == scene.image.shape
        h, w = out.shape
        for poly in out.polygons:  # la vérité terrain reste dans l'image
            assert poly[:, 0].min() >= -1 and poly[:, 0].max() <= w + 1
            assert poly[:, 1].min() >= -1 and poly[:, 1].max() <= h + 1

    def test_perturbations_have_expected_effect(self, scene):
        img = scene.image
        lap = lambda im: cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()  # noqa: E731
        assert perturb_image(img, "low_light", 1).mean() < img.mean()
        assert perturb_image(img, "overexposure", 1).mean() > img.mean()
        assert lap(perturb_image(img, "gaussian_blur", 1)) < lap(img)
        assert np.abs(perturb_image(img, "gaussian_noise", 1).astype(int) - img).mean() > 5
        assert not np.array_equal(perturb_image(img, "occlusion", 0), img)

    def test_rotation_preserves_object_area(self, scene):
        rot = apply_perturbation(scene, "rotation", 25)
        assert np.allclose(rot.areas, scene.areas, rtol=1e-3)

    def test_robustness_suite_and_ranking(self, scene):
        from src.inference import BaselinePredictor

        samples = [scene, make_scene(seed=1)]
        df = run_robustness_suite({"baseline_opencv": BaselinePredictor()}, samples,
                                  perturbations=["low_light", "gaussian_blur"], verbose=False)
        assert len(df) == 1 + 2 * 2
        assert {"map50", "fg_iou", "recall", "latency_ms"} <= set(df.columns)
        assert df.fg_iou.between(0, 1).all()
        assert "retention" in robustness_summary(df)
        assert len(resilience_ranking(df)) == 1


# =========================================================================== #
# C. Tests logiciels unitaires
# =========================================================================== #
class TestImageIO:
    def test_load_valid_image(self, tmp_path, scene):
        path = tmp_path / "déchets été.jpg"  # chemin avec accents (Windows)
        save_image(path, scene.image)
        img = load_image(path)
        assert img.ndim == 3 and img.shape[2] == 3 and img.shape[:2] == scene.shape
        assert img.dtype == np.uint8 and not np.isnan(img.astype(np.float32)).any()

    def test_corrupted_or_missing_image_raises(self, tmp_path):
        bad = tmp_path / "corrupt.jpg"
        bad.write_bytes(b"pas une image")
        with pytest.raises(ImageLoadError):
            load_image(bad)
        with pytest.raises(ImageLoadError):
            load_image(tmp_path / "absente.jpg")

    def test_validate_image(self):
        assert validate_image(np.zeros((20, 30), np.uint8)).shape == (20, 30, 3)
        arr = np.zeros((20, 20, 3), np.float32)
        arr[0, 0, 0] = np.nan
        with pytest.raises(ImageLoadError):
            validate_image(arr)
        with pytest.raises(ImageLoadError):
            validate_image(np.zeros((2, 2, 3), np.uint8))


class TestSegmentationMetrics:
    def test_iou_dice_identical_and_disjoint(self):
        a = np.zeros((10, 10), bool)
        a[2:6, 2:6] = True
        b = np.zeros_like(a)
        b[7:9, 7:9] = True
        assert mask_iou(a, a) == 1.0 and dice_score(a, a) == 1.0
        assert mask_iou(a, b) == 0.0 and dice_score(a, b) == 0.0

    def test_iou_dice_partial_overlap(self):
        a = np.zeros((10, 10), bool)
        a[0:4, 0:4] = True  # 16 px
        b = np.zeros_like(a)
        b[0:4, 2:6] = True  # 16 px, intersection 8
        assert mask_iou(a, b) == pytest.approx(8 / 24)
        assert dice_score(a, b) == pytest.approx(16 / 32)

    def test_empty_masks_and_shape_mismatch(self):
        z = np.zeros((5, 5), bool)
        assert mask_iou(z, z) == 1.0 and dice_score(z, z) == 1.0
        with pytest.raises(ValueError):
            mask_iou(z, np.zeros((4, 4), bool))

    def test_box_iou(self):
        m = box_iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
        assert m[0] == pytest.approx([1.0, 50 / 150, 0.0])


class TestPostprocessing:
    def test_filter_by_confidence(self, scene):
        p = Prediction(np.zeros((3, 4)), [0.1, 0.5, 0.9], [0, 1, 2], scene.shape)
        f = filter_by_confidence(p, 0.5)
        assert len(f) == 2 and (f.scores >= 0.5).all()
        assert len(filter_by_confidence(p, 1.0)) == 0
        assert len(filter_by_confidence(Prediction.empty(scene.shape), 0.3)) == 0
        with pytest.raises(ValueError):
            filter_by_confidence(p, 1.5)

    def test_nms_removes_overlaps(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]], np.float32)
        keep = nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5)
        assert sorted(keep.tolist()) == [0, 2]
        keep_cls = nms(boxes, np.array([0.9, 0.8, 0.7]), 0.5, classes=np.array([0, 1, 0]))
        assert len(keep_cls) == 3  # classes différentes : pas de suppression

    def test_semantic_to_instances_and_summary(self):
        sem = np.zeros((50, 50), np.uint8)
        sem[5:20, 5:20] = 1
        sem[30:45, 30:45] = 3
        pred = semantic_to_instances(sem, min_area=10)
        assert len(pred) == 2 and sorted(pred.classes.tolist()) == [0, 2]
        table, stats = summarize_prediction(pred)
        assert stats["n_objets"] == 2 and table.nombre.sum() == 2

    def test_summary_without_detection_does_not_crash(self, scene):
        table, stats = summarize_prediction(Prediction.empty(scene.shape, with_masks=True))
        assert stats["n_objets"] == 0 and table.nombre.sum() == 0 and len(table) == NUM_CLASSES


class TestOpenCVProcessing:
    def test_baseline_inference(self, scene):
        pred = OpenCVBaseline().predict(scene.image)
        assert isinstance(pred, Prediction) and pred.masks.shape[1:] == scene.shape
        assert len(pred) >= 1 and np.all((pred.scores >= 0) & (pred.scores <= 1))
        assert mask_iou(pred.foreground_mask(), scene.binary_mask()) > 0.5

    def test_baseline_fit_save_load(self, scene, tmp_path):
        model = OpenCVBaseline()
        res = model.fit([scene], grid={"dist_floor": [8.0, 15.0], "sat_delta": [60.0]}, verbose=False)
        assert 0 <= res["best_iou"] <= 1
        model.save(tmp_path / "b.json")
        assert OpenCVBaseline.load(tmp_path / "b.json").params == model.params

    def test_letterbox_roundtrip(self, scene):
        lb, meta = letterbox(scene.image, 128)
        assert lb.shape == (128, 128, 3)
        back = unletterbox(lb, meta)
        assert back.shape == scene.image.shape

    def test_augmentation_keeps_image_mask_aligned(self, scene):
        mask = scene.semantic_mask()
        img_f, mask_f = hflip(scene.image, mask)
        assert np.array_equal(mask_f[:, ::-1], mask)
        aug = SegAugmenter(seed=0)
        for _ in range(5):
            im, m = aug(scene.image, mask)
            assert im.shape == scene.image.shape and m.shape == mask.shape
            assert set(np.unique(m)) <= set(np.unique(mask)) | {0}
        assert clahe_enhance(scene.image).shape == scene.image.shape
        mos, mm = mosaic4([scene.image] * 4, 128, [mask] * 4)
        assert mos.shape == (128, 128, 3) and mm.shape == (128, 128)


class TestData:
    def test_taco_label_harmonization(self):
        assert map_category("Clear plastic bottle", "Bottle") == "bottle_can"
        assert map_category("Drink can", "Can") == "bottle_can"
        assert map_category("Paper cup", "Cup") == "paper_cardboard"
        assert map_category("Metal bottle cap", "Bottle cap") == "metal_glass"
        assert map_category("Plastic film", "Plastic bag & wrapper") == "plastic"
        assert map_category("Cigarette", "Cigarette") == "other"
        assert map_category("Inconnu", "Inconnu") is None

    def test_yolo_label_roundtrip(self, tmp_path):
        poly = np.array([[10, 20], [60, 20], [60, 80]], np.float32)
        line = polygon_to_yolo_line(2, poly, 100, 100)
        vals = np.array(line.split()[1:], float)
        assert line.startswith("2 ") and vals.min() >= 0 and vals.max() <= 1
        (tmp_path / "a.txt").write_text(line + "\n0 0.5 0.5 0.2 0.2\n")
        polys, cls = read_yolo_label(tmp_path / "a.txt", 100, 100)
        assert cls.tolist() == [2, 0] and np.allclose(polys[0], poly, atol=1e-3) and polys[1].shape == (4, 2)

    def test_split_without_leakage(self):
        n = 60
        df = pd.DataFrame({"file_name": [f"img{i}.jpg" for i in range(n)], "group": np.arange(n) // 2,
                           "dominant_class": [CLASS_NAMES[i % 5] for i in range(n)]})
        df["split"] = split_dataset(df, 0.15, 0.15, seed=0)
        assert set(df.split) == {"train", "val", "test"}
        assert check_no_leakage(df)["ok"]
        assert df.groupby("group").split.nunique().max() == 1  # quasi-doublons dans le même split

    def test_near_duplicate_grouping(self, scene):
        bits = np.stack([dhash_bits(scene.image), dhash_bits(scene.image), dhash_bits(np.rot90(scene.image).copy())])
        groups = group_near_duplicates(bits, 4)
        assert groups[0] == groups[1] and groups[0] != groups[2]

    def test_prepared_dataset_structure(self, mini_dataset):
        cfg, data = mini_dataset
        d = cfg.dataset_dir
        assert (d / "data.yaml").is_file() and data["report"]["leakage_check"]["ok"]
        n = 0
        for split in ("train", "val", "test"):
            for img in (d / "images" / split).glob("*.jpg"):
                n += 1
                assert (d / "masks" / split / f"{img.stem}.png").is_file()
                for line in (d / "labels" / split / f"{img.stem}.txt").read_text().splitlines():
                    v = np.array(line.split()[1:], float)
                    assert int(line.split()[0]) in range(NUM_CLASSES) and v.min() >= 0 and v.max() <= 1
        assert n == len(data["images"]) > 0
        samples = load_samples(d, "train")
        n_obj = data["objects"].query("split == 'train'").shape[0]
        assert sum(len(s.classes) for s in samples) == n_obj


class TestModels:
    def test_unet_forward_shapes(self):
        torch = pytest.importorskip("torch")
        from src.seg_models import build_seg_model

        model = build_seg_model("unet", NUM_CLASSES + 1, base_channels=8).eval()
        with torch.no_grad():
            assert model(torch.zeros(1, 3, 64, 64)).shape == (1, NUM_CLASSES + 1, 64, 64)
            assert model(torch.zeros(1, 3, 50, 70)).shape == (1, NUM_CLASSES + 1, 50, 70)

    def test_torch_seg_predictor_on_cpu(self, tmp_path, scene):
        torch = pytest.importorskip("torch")
        from src.inference import TorchSegPredictor
        from src.seg_models import build_seg_model

        model = build_seg_model("unet", NUM_CLASSES + 1, base_channels=8)
        torch.save({"state_dict": model.state_dict(), "arch": "unet", "num_classes": NUM_CLASSES + 1,
                    "base_channels": 8, "img_size": 64}, tmp_path / "seg.pt")
        pred = TorchSegPredictor(tmp_path / "seg.pt").predict(scene.image, conf=0.0)
        assert pred.semantic_mask.shape == scene.shape and pred.semantic_mask.max() <= NUM_CLASSES

    def test_yolo_cpu_inference_runs(self, scene):
        YOLO = pytest.importorskip("ultralytics").YOLO
        model = YOLO("yolo11n.yaml")  # architecture seule : aucun téléchargement
        res = model.predict(scene.image, imgsz=64, device="cpu", verbose=False)
        assert len(res) == 1 and res[0].boxes is not None


# =========================================================================== #
# D. Tests fonctionnels de l'interface Streamlit
# =========================================================================== #
@pytest.fixture
def app_env(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    monkeypatch.setenv("ECOVISION_MODELS_DIR", str(tmp_path / "no_models"))  # aucun poids → baseline seule
    monkeypatch.setenv("ECOVISION_MODE", "quick")
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)


class TestStreamlitApp:
    def test_app_starts_without_models(self, app_env):
        at = app_env.run()
        assert not at.exception
        assert at.selectbox(key="model").options == [MODEL_DISPLAY_NAMES["baseline_opencv"]]
        assert any("Aucun poids" in i.value for i in at.sidebar.info)

    def test_app_runs_detection_on_example(self, app_env):
        at = app_env.run()
        examples = [o for o in at.selectbox(key="example").options if o.startswith("Exemple")]
        assert examples, "aucune image d'exemple dans assets/examples"
        at.selectbox(key="example").set_value(examples[0]).run()
        assert not at.exception
        labels = [m.label for m in at.metric]
        assert "Déchets détectés" in labels and "Temps d'inférence (CPU)" in labels

    def test_app_handles_no_detection(self, app_env):
        at = app_env.run()
        ex = [o for o in at.selectbox(key="example").options if o.startswith("Exemple")][0]
        at.selectbox(key="example").set_value(ex)
        at.slider(key="conf").set_value(1.0).run()
        assert not at.exception
        assert any("Aucun déchet détecté" in w.value for w in at.warning)

    def test_app_with_perturbation(self, app_env):
        at = app_env.run()
        ex = [o for o in at.selectbox(key="example").options if o.startswith("Exemple")][0]
        at.selectbox(key="example").set_value(ex)
        at.selectbox(key="perturbation").set_value("low_light").run()
        assert not at.exception
