"""Prétraitement et post-traitement NumPy du détecteur, sans modèle."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from PIL import Image

from app.detector import postprocess, preprocess, sigmoid

CUP, PHONE = 1, 2
LABELS = {"cup": CUP, "cell phone": PHONE}
NEG = -20.0  # logit d'une classe absente : sigmoïde ~ 2e-9


def logit(p: float) -> float:
    return math.log(p / (1 - p))


def outputs(scores: dict[tuple[int, int], float], boxes: list[list[float]], num_classes: int = 4):
    """Logits (1, Q, C) à NEG partout sauf aux couples (requête d'objet, classe) donnés, et boîtes (1, Q, 4)."""
    q = len(boxes)
    logits = np.full((1, q, num_classes), NEG, dtype=np.float32)
    for (query, cls), p in scores.items():
        logits[0, query, cls] = logit(p)
    return logits, np.array([boxes], dtype=np.float32)


def test_hand_computed_case_non_square_image():
    # Image 200 x 100 ; requête d'objet 0 : tasse à 0,8, boîte centrée (0,5 ; 0,5), largeur 0,2, hauteur 0,4
    # -> x : 0,4 x 200 = 80 à 0,6 x 200 = 120 ; y : 0,3 x 100 = 30 à 0,7 x 100 = 70
    logits, boxes = outputs({(0, CUP): 0.8, (1, PHONE): 0.6}, [[0.5, 0.5, 0.2, 0.4], [0.25, 0.75, 0.1, 0.1]])
    dets = postprocess(logits, boxes, image_width=200, image_height=100, label_ids=LABELS, threshold=0.5)
    assert [d.label for d in dets] == ["cup", "cell phone"]
    assert dets[0].score == pytest.approx(0.8, abs=1e-6)
    assert dets[0].box == pytest.approx((80.0, 30.0, 120.0, 70.0), abs=1e-4)
    # téléphone : cx 0,25 x 200 = 50, cy 0,75 x 100 = 75, demi-largeur 10, demi-hauteur 5
    assert dets[1].box == pytest.approx((40.0, 70.0, 60.0, 80.0), abs=1e-4)


def test_scaling_uses_width_for_x_and_height_for_y():
    logits, boxes = outputs({(0, CUP): 0.9}, [[0.5, 0.5, 1.0, 1.0]])
    dets = postprocess(logits, boxes, image_width=640, image_height=480, label_ids=LABELS, threshold=0.5)
    assert dets[0].box == pytest.approx((0.0, 0.0, 640.0, 480.0), abs=1e-3)


def test_other_classes_and_low_scores_are_dropped():
    logits, boxes = outputs({(0, 0): 0.99, (1, 3): 0.95, (2, CUP): 0.49}, [[0.5, 0.5, 0.1, 0.1]] * 3)
    assert postprocess(logits, boxes, 100, 100, LABELS, threshold=0.5) == []


def test_threshold_is_inclusive():
    logits, boxes = outputs({(0, CUP): 0.5}, [[0.5, 0.5, 0.1, 0.1]])
    score = float(sigmoid(logits[0, 0, CUP]))
    assert len(postprocess(logits, boxes, 100, 100, LABELS, threshold=score)) == 1


def test_one_query_can_yield_two_classes():
    # Deux requêtes d'objet, donc deux couples gardés : les deux classes de la requête d'objet 0
    logits, boxes = outputs({(0, CUP): 0.7, (0, PHONE): 0.6}, [[0.5, 0.5, 0.2, 0.2], [0.1, 0.1, 0.1, 0.1]])
    assert [d.label for d in postprocess(logits, boxes, 100, 100, LABELS, 0.5)] == ["cup", "cell phone"]


def test_top_k_over_queries_times_classes():
    # 2 requêtes d'objet -> 2 couples (requête d'objet, classe) gardés au total, toutes classes confondues (comme Hugging Face) :
    # la tasse à 0,7 est éliminée par deux couples d'une autre classe de score plus élevé.
    logits, boxes = outputs({(0, 0): 0.95, (1, 3): 0.9, (1, CUP): 0.7}, [[0.5, 0.5, 0.1, 0.1]] * 2)
    assert postprocess(logits, boxes, 100, 100, LABELS, threshold=0.5) == []


def test_sorted_by_descending_score():
    logits, boxes = outputs({(0, CUP): 0.6, (1, CUP): 0.9, (2, PHONE): 0.75}, [[0.5, 0.5, 0.1, 0.1]] * 3)
    scores = [d.score for d in postprocess(logits, boxes, 100, 100, LABELS, 0.5)]
    assert scores == sorted(scores, reverse=True) and len(scores) == 3


def test_boxes_clipped_to_image():
    logits, boxes = outputs({(0, CUP): 0.9}, [[0.05, 0.95, 0.3, 0.3]])
    (det,) = postprocess(logits, boxes, 200, 100, LABELS, 0.5)
    assert det.box == pytest.approx((0.0, 80.0, 40.0, 100.0), abs=1e-4)


def test_sigmoid_has_no_overflow_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        values = sigmoid(np.array([-1e4, -50.0, 0.0, 50.0, 1e4], dtype=np.float32))
    assert values[0] == 0.0 and values[2] == 0.5 and values[-1] == 1.0


def test_preprocess_shape_range_and_channel_order():
    red = Image.new("RGB", (300, 200), (255, 0, 0))
    x = preprocess(red, 640, 640, 1 / 255)
    assert x.shape == (1, 3, 640, 640) and x.dtype == np.float32 and x.flags["C_CONTIGUOUS"]
    assert np.allclose(x[0, 0], 1.0) and np.allclose(x[0, 1:], 0.0)


def test_preprocess_non_square_target():
    # Entrée de modèle non carrée : hauteur 320, largeur 640 (ordre (N, C, H, W))
    assert preprocess(Image.new("RGB", (300, 200)), 320, 640, 1 / 255).shape == (1, 3, 320, 640)


def test_postprocess_matches_hugging_face():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from types import SimpleNamespace

    from transformers.models.rt_detr.image_processing_rt_detr import RTDetrImageProcessor

    rng = np.random.default_rng(0)
    logits = rng.normal(-4, 2.5, size=(1, 300, 80)).astype(np.float32)
    boxes = rng.uniform(0.05, 0.95, size=(1, 300, 4)).astype(np.float32)
    boxes[..., 2:] *= 0.2
    labels = {"cup": 41, "cell phone": 67}
    width, height = 640, 427
    out = SimpleNamespace(logits=torch.from_numpy(logits), pred_boxes=torch.from_numpy(boxes))
    ref = RTDetrImageProcessor().post_process_object_detection(out, threshold=0.3, target_sizes=[(height, width)])[0]
    expected = sorted(
        [
            (int(lab), float(s), np.clip(b.numpy(), 0, [width, height, width, height]))
            for lab, s, b in zip(ref["labels"], ref["scores"], ref["boxes"])
            if int(lab) in labels.values()
        ],
        key=lambda t: -t[1],
    )
    ours = postprocess(logits, boxes, width, height, labels, threshold=0.3)
    assert len(expected) > 0 and len(ours) == len(expected)
    for d, (lab, s, b) in zip(ours, expected):
        assert labels[d.label] == lab
        assert d.score == pytest.approx(s, abs=1e-6)
        assert np.allclose(d.box, b, atol=1e-3)


def test_preprocess_close_to_hugging_face():
    # Le processeur Hugging Face redimensionne avec torchvision (bilinéaire avec anticrénelage),
    # le service avec Pillow (bilinéaire) : écart attendu d'au plus quelques niveaux sur 255.
    pytest.importorskip("torchvision")
    pytest.importorskip("transformers")
    from transformers.models.rt_detr.image_processing_rt_detr import RTDetrImageProcessor

    proc = RTDetrImageProcessor(
        do_resize=True, size={"height": 640, "width": 640}, resample=2,
        do_rescale=True, rescale_factor=1 / 255, do_normalize=False, do_pad=False,
    )
    rng = np.random.default_rng(0)
    smooth = rng.integers(0, 256, size=(30, 40, 3), dtype=np.uint8)
    image = Image.fromarray(smooth).resize((1000, 750), Image.Resampling.BICUBIC)
    ref = proc(images=image, return_tensors="pt")["pixel_values"].numpy()
    ours = preprocess(image, 640, 640, 1 / 255)
    assert ref.shape == ours.shape
    assert np.abs(ref - ours).max() <= 3 / 255 + 1e-6
    assert np.abs(ref - ours).mean() < 0.5 / 255
