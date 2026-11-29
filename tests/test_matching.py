"""IoU, appariement glouton et métriques d'évaluation sur des cas construits à la main."""

from __future__ import annotations

import numpy as np
import pytest

from evaluation.data import GroundTruthBox, ImageAnnotations
from evaluation.matching import iou, match
from evaluation.metrics import Prediction, bootstrap, choose_threshold, evaluate, paired_bootstrap, per_image_counts

# IoU


def test_iou_identical_and_disjoint():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_iou_touching_edges_is_zero():
    assert iou((0, 0, 10, 10), (10, 0, 20, 10)) == 0.0


def test_iou_half_overlap():
    # intersection 5 x 10 = 50, union 100 + 100 - 50 = 150
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_iou_contained_box():
    assert iou((0, 0, 10, 10), (0, 0, 5, 10)) == pytest.approx(0.5)


def test_iou_degenerate_boxes():
    assert iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0
    assert iou((5, 5, 5, 5), (0, 0, 10, 10)) == 0.0


# Appariement


def test_match_at_exact_threshold_is_true_positive():
    r = match([(0, 0, 5, 10)], [0.9], [(0, 0, 10, 10)])
    assert r.pred_status == ["tp"] and r.fn == 0


def test_match_below_threshold_gives_fp_and_fn():
    r = match([(0, 0, 4, 10)], [0.9], [(0, 0, 10, 10)])
    assert r.pred_status == ["fp"] and r.fn == 1
    assert r.pred_iou[0] == pytest.approx(0.4)


def test_duplicate_prediction_is_false_positive():
    # Deux prédictions sur le même objet : la plus haute en score l'emporte, même avec une IoU plus faible.
    gt = [(0, 0, 10, 10)]
    r = match([(0, 0, 10, 10), (0, 0, 10, 8)], [0.6, 0.9], gt)
    assert r.pred_status == ["fp", "tp"] and r.pred_gt == [-1, 0] and r.fn == 0


def test_prediction_takes_highest_iou_reference():
    gts = [(0, 0, 10, 10), (2, 0, 12, 10)]
    r = match([(2, 0, 12, 10)], [0.9], gts)
    assert r.pred_gt == [1] and r.gt_matched == [False, True]


def test_greedy_matching_is_not_globally_optimal():
    # Règle COCOeval : A (score le plus haut) prend B2 (IoU 1,0) ; B ne recouvre que B2 -> FP, B1 manquée.
    gt1, gt2 = (0, 0, 10, 10), (6, 0, 16, 10)
    pred_a, pred_b = (6, 0, 16, 10), (8, 0, 18, 10)
    r = match([pred_a, pred_b], [0.9, 0.8], [gt1, gt2])
    assert r.pred_status == ["tp", "fp"] and r.gt_matched == [False, True] and r.fn == 1


def test_result_does_not_depend_on_input_order():
    gts = [(0, 0, 10, 10), (20, 20, 30, 30)]
    preds = [(0, 0, 10, 9), (0, 0, 10, 10), (21, 21, 30, 30)]
    scores = [0.5, 0.9, 0.7]
    a = match(preds, scores, gts)
    b = match(preds[::-1], scores[::-1], gts)
    assert (a.tp, a.fp, a.fn) == (b.tp, b.fp, b.fn) == (2, 1, 0)


def test_no_prediction_and_no_reference():
    assert match([], [], [(0, 0, 10, 10)]).fn == 1
    r = match([(0, 0, 10, 10)], [0.9], [])
    assert r.pred_status == ["fp"] and r.fn == 0


def test_crowd_reference_absorbs_predictions_without_fn():
    crowd = (0, 0, 100, 100)
    r = match([(10, 10, 20, 20), (50, 50, 60, 60)], [0.9, 0.8], [crowd], [True])
    assert r.pred_status == ["ignored", "ignored"] and r.tp == 0 and r.fp == 0 and r.fn == 0


def test_regular_reference_preferred_over_crowd():
    r = match([(0, 0, 10, 10)], [0.9], [(0, 0, 100, 100), (0, 0, 10, 10)], [True, False])
    assert r.pred_status == ["tp"] and r.pred_gt == [1]


def test_matching_agrees_with_pycocotools():
    """Même nombre de vrais positifs que COCOeval sur des boîtes aléatoires."""
    pytest.importorskip("pycocotools")
    import contextlib
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    rng = np.random.default_rng(1)
    images, annotations, results, ours = [], [], [], 0
    for img_id in range(1, 41):
        images.append({"id": img_id, "width": 200, "height": 200})
        gts = [tuple(b) for b in _random_boxes(rng, rng.integers(0, 5))]
        preds = [tuple(b) for b in _random_boxes(rng, rng.integers(0, 6))]
        preds += [(g[0] + rng.uniform(-6, 6), g[1] + rng.uniform(-6, 6), g[2], g[3]) for g in gts[:2]]
        scores = rng.uniform(0.05, 1, size=len(preds)).round(4).tolist()
        for g in gts:
            annotations.append({"id": len(annotations) + 1, "image_id": img_id, "category_id": 1, "iscrowd": 0,
                                "bbox": [g[0], g[1], g[2] - g[0], g[3] - g[1]], "area": (g[2] - g[0]) * (g[3] - g[1])})
        for p, s in zip(preds, scores):
            results.append({"image_id": img_id, "category_id": 1, "bbox": [p[0], p[1], p[2] - p[0], p[3] - p[1]], "score": s})
        ours += match(preds, scores, gts).tp
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = {"images": images, "annotations": annotations, "categories": [{"id": 1, "name": "cup"}]}
        gt.createIndex()
        ev = COCOeval(gt, gt.loadRes(results), iouType="bbox")
        ev.evaluate()
    coco_tp = sum(
        int(np.sum(e["dtMatches"][0] > 0))
        for e in ev.evalImgs
        if e is not None and e["aRng"] == ev.params.areaRng[0]
    )
    assert ours == coco_tp and ours > 20


def _random_boxes(rng, n):
    xy = rng.uniform(0, 150, size=(n, 2))
    wh = rng.uniform(10, 50, size=(n, 2))
    return np.concatenate([xy, xy + wh], axis=1).round(1)


# Métriques sur un petit jeu construit


def _dataset():
    def gt(box, area=500.0):
        return GroundTruthBox(box, area, False, 0)

    images = {
        1: ImageAnnotations(1, 100, 100, {"cup": [gt((0, 0, 10, 10)), gt((50, 50, 90, 90), 5000.0)], "cell phone": []}),
        2: ImageAnnotations(2, 100, 100, {"cup": [], "cell phone": [gt((10, 10, 40, 40), 900.0)]}),
        3: ImageAnnotations(3, 100, 100, {"cup": [], "cell phone": []}),  # image sans cible
    }
    preds = {
        1: [Prediction("cup", 0.9, (0, 0, 10, 10)), Prediction("cup", 0.3, (50, 50, 90, 90))],
        2: [Prediction("cell phone", 0.8, (10, 10, 40, 40)), Prediction("cup", 0.6, (60, 60, 70, 70))],
        3: [Prediction("cup", 0.7, (0, 0, 20, 20)), Prediction("cell phone", 0.2, (0, 0, 5, 5))],
    }
    return images, preds


def test_evaluate_counts_and_negatives():
    images, preds = _dataset()
    r = evaluate(images, preds, [1, 2, 3], threshold=0.5)
    cup, phone = r["per_class"]["cup"], r["per_class"]["cell phone"]
    assert (cup["tp"], cup["fp"], cup["fn"]) == (1, 2, 1)
    assert cup["precision"] == pytest.approx(1 / 3) and cup["recall"] == pytest.approx(0.5)
    assert (phone["tp"], phone["fp"], phone["fn"]) == (1, 0, 0)
    assert cup["recall_by_size"]["small"] == {"gt": 1, "tp": 1, "recall": 1.0}
    assert cup["recall_by_size"]["medium"] == {"gt": 1, "tp": 0, "recall": 0.0}
    neg = r["negatives"]
    assert neg["images"] == 1
    assert neg["per_class"]["cup"] == {"false_detections": 1, "images_with_false_detection": 1}
    assert neg["per_class"]["cell phone"] == {"false_detections": 0, "images_with_false_detection": 0}


def test_lower_threshold_recovers_low_score_detection():
    images, preds = _dataset()
    r = evaluate(images, preds, [1, 2, 3], threshold=0.25)
    assert r["per_class"]["cup"]["tp"] == 2
    assert r["negatives"]["all_classes"] == {"false_detections": 1, "images_with_false_detection": 1}
    assert r["negatives"]["per_class"]["cell phone"]["false_detections"] == 0


def test_choose_threshold_maximizes_mean_f1():
    images, preds = _dataset()
    choice = choose_threshold(images, preds, [1, 2, 3], grid=(0.25, 0.5, 0.65, 0.75))
    # F1 cup : 0,25 -> 2/3 (VP 2, FP 2) ; 0,5 -> 0,4 ; 0,65 -> 0,5 ; 0,75 -> 2/3 (VP 1, FN 1).
    # F1 cell phone = 1 partout. Égalité entre 0,25 et 0,75 : le seuil le plus haut est retenu.
    assert [round(row["mean_f1"], 4) for row in choice["dev_curve"]] == [0.8333, 0.7, 0.75, 0.8333]
    assert choice["chosen"] == 0.75


def test_bootstrap_is_reproducible_and_brackets_estimate():
    images, preds = _dataset()
    counts = per_image_counts(images, preds, [1, 2, 3], 0.5)
    a = bootstrap(counts, n_resamples=200, seed=0)
    b = bootstrap(counts, n_resamples=200, seed=0)
    assert a == b
    lo, hi = a["per_class"]["cup"]["recall"]
    assert lo <= 0.5 <= hi


def test_paired_bootstrap_difference():
    images, preds = _dataset()
    counts = per_image_counts(images, preds, [1, 2, 3], 0.5)
    same = paired_bootstrap(counts, counts, n_resamples=200, seed=0)
    assert same["per_class"]["cup"]["recall"] == {"difference": 0.0, "interval": [0.0, 0.0]}
    # Configuration b : la tasse de score 0,3 est trouvée, d'où un rappel cup de 1 au lieu de 0,5
    better = per_image_counts(images, preds, [1, 2, 3], 0.25)
    diff = paired_bootstrap(counts, better, n_resamples=200, seed=0)["per_class"]["cup"]["recall"]
    assert diff["difference"] == pytest.approx(-0.5)
    assert diff["interval"][0] <= -0.5 <= diff["interval"][1] <= 0
