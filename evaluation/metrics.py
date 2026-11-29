"""Précision, rappel, fausses détections sur les images sans cible, choix du seuil et bootstrap."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.config import TARGET_LABELS
from evaluation.data import ImageAnnotations, size_bucket
from evaluation.matching import Box, MatchResult, match

IOU_THRESHOLD = 0.5
THRESHOLD_GRID = tuple(float(t) for t in np.round(np.arange(0.10, 0.901, 0.05), 2))
SIZE_BUCKETS = ("small", "medium", "large")


@dataclass(frozen=True)
class Prediction:
    label: str
    score: float
    box: Box


Predictions = dict[int, list[Prediction]]  # identifiant d'image -> prédictions (score >= seuil minimal du cache)


def kept(preds: list[Prediction], label: str, threshold: float) -> list[Prediction]:
    return [p for p in preds if p.label == label and p.score >= threshold]


def match_image(ann: ImageAnnotations, preds: list[Prediction], label: str, threshold: float) -> tuple[list[Prediction], MatchResult]:
    ps = kept(preds, label, threshold)
    gts = ann.targets[label]
    result = match([p.box for p in ps], [p.score for p in ps], [g.box for g in gts], [g.iscrowd for g in gts], IOU_THRESHOLD)
    return ps, result


def ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def f1(precision: float | None, recall: float | None) -> float:
    if not precision or not recall:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def per_image_counts(images: dict[int, ImageAnnotations], preds: Predictions, ids: list[int], threshold: float) -> dict[str, dict[str, np.ndarray]]:
    """Pour chaque classe, tableaux tp, fp, fn alignés sur ids (base du bootstrap)."""
    out = {c: {k: np.zeros(len(ids), dtype=np.int64) for k in ("tp", "fp", "fn")} for c in TARGET_LABELS}
    for n, i in enumerate(ids):
        for c in TARGET_LABELS:
            _, r = match_image(images[i], preds.get(i, []), c, threshold)
            out[c]["tp"][n], out[c]["fp"][n], out[c]["fn"][n] = r.tp, r.fp, r.fn
    return out


def evaluate(images: dict[int, ImageAnnotations], preds: Predictions, ids: list[int], threshold: float) -> dict:
    """Précision, rappel et F1 par classe, rappel par taille, fausses détections sur les images sans cible."""
    per_class = {}
    for c in TARGET_LABELS:
        tp = fp = fn = 0
        size_gt = {b: 0 for b in SIZE_BUCKETS}
        size_tp = {b: 0 for b in SIZE_BUCKETS}
        for i in ids:
            _, r = match_image(images[i], preds.get(i, []), c, threshold)
            tp, fp, fn = tp + r.tp, fp + r.fp, fn + r.fn
            for g, m in zip(images[i].targets[c], r.gt_matched):
                if g.iscrowd:
                    continue
                b = size_bucket(g.area)
                size_gt[b] += 1
                size_tp[b] += int(m)
        precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
        per_class[c] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "gt": tp + fn,
            "precision": precision,
            "recall": recall,
            "f1": f1(precision, recall),
            "recall_by_size": {
                b: {"gt": size_gt[b], "tp": size_tp[b], "recall": ratio(size_tp[b], size_gt[b])} for b in SIZE_BUCKETS
            },
        }

    negatives = [i for i in ids if images[i].is_negative]
    neg = {"images": len(negatives), "per_class": {}}
    any_fd = np.zeros(len(negatives), dtype=bool)
    total = 0
    for c in TARGET_LABELS:
        counts = np.array([len(kept(preds.get(i, []), c, threshold)) for i in negatives], dtype=np.int64)
        neg["per_class"][c] = {"false_detections": int(counts.sum()), "images_with_false_detection": int((counts > 0).sum())}
        any_fd |= counts > 0
        total += int(counts.sum())
    neg["all_classes"] = {"false_detections": total, "images_with_false_detection": int(any_fd.sum())}

    return {
        "threshold": threshold,
        "images": len(ids),
        "per_class": per_class,
        "mean_f1": float(np.mean([per_class[c]["f1"] for c in TARGET_LABELS])),
        "negatives": neg,
    }


def choose_threshold(images: dict[int, ImageAnnotations], preds: Predictions, dev_ids: list[int], grid=THRESHOLD_GRID) -> dict:
    """Seuil qui maximise la moyenne des F1 des deux classes sur le split dev.

    En cas d'égalité, le seuil le plus haut est retenu (moins de fausses détections).
    """
    curve = []
    for t in grid:
        r = evaluate(images, preds, dev_ids, t)
        curve.append({
            "threshold": t,
            "mean_f1": r["mean_f1"],
            **{f"{k}_{c}": r["per_class"][c][k] for c in TARGET_LABELS for k in ("precision", "recall", "f1")},
        })
    best = max(curve, key=lambda row: (round(row["mean_f1"], 12), row["threshold"]))
    return {
        "chosen": best["threshold"],
        "criterion": "maximum de la moyenne des F1 (cup, cell phone) sur le split dev",
        "grid": list(grid),
        "dev_curve": curve,
    }


def _resampled_precision_recall(a: dict[str, np.ndarray], idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Précision et rappel de chaque tirage (une ligne de idx = un tirage d'images)."""
    tp, fp, fn = a["tp"][idx].sum(1), a["fp"][idx].sum(1), a["fn"][idx].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return tp / (tp + fp), tp / (tp + fn)


def _interval(values: np.ndarray, level: float) -> list[float]:
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    return [float(np.nanpercentile(values, lo)), float(np.nanpercentile(values, hi))]


def bootstrap(counts: dict[str, dict[str, np.ndarray]], n_resamples: int = 1000, seed: int = 0, level: float = 0.95) -> dict:
    """Intervalles de confiance par bootstrap (tirage des images avec remise), méthode des centiles."""
    n = len(next(iter(counts.values()))["tp"])
    idx = np.random.default_rng(seed).integers(0, n, size=(n_resamples, n))
    out = {"n_resamples": n_resamples, "seed": seed, "level": level, "per_class": {}}
    for c, a in counts.items():
        precision, recall = _resampled_precision_recall(a, idx)
        out["per_class"][c] = {"precision": _interval(precision, level), "recall": _interval(recall, level)}
    return out


def paired_bootstrap(
    counts_a: dict[str, dict[str, np.ndarray]],
    counts_b: dict[str, dict[str, np.ndarray]],
    n_resamples: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> dict:
    """Différence a - b de précision et de rappel, avec intervalle de confiance par bootstrap apparié.

    Les deux configurations sont évaluées sur les mêmes images : chaque tirage reprend les mêmes
    images pour a et pour b, ce qui tient compte de la corrélation entre les résultats des deux
    configurations sur une même image.
    """
    n = len(next(iter(counts_a.values()))["tp"])
    idx = np.random.default_rng(seed).integers(0, n, size=(n_resamples, n))
    full = np.arange(n)[None]
    out = {"n_resamples": n_resamples, "seed": seed, "level": level, "per_class": {}}
    for c in counts_a:
        (pa, ra), (pb, rb) = _resampled_precision_recall(counts_a[c], idx), _resampled_precision_recall(counts_b[c], idx)
        (pa0, ra0), (pb0, rb0) = _resampled_precision_recall(counts_a[c], full), _resampled_precision_recall(counts_b[c], full)
        out["per_class"][c] = {
            "precision": {"difference": float(pa0[0] - pb0[0]), "interval": _interval(pa - pb, level)},
            "recall": {"difference": float(ra0[0] - rb0[0]), "interval": _interval(ra - rb, level)},
        }
    return out
