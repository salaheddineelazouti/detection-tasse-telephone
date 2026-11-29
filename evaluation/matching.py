"""IoU et appariement glouton des prédictions aux boîtes de référence, une image et une classe à la fois.

Règle (celle de COCOeval, pycocotools) :
- les prédictions sont parcourues par score décroissant ;
- chacune est appariée à la boîte de référence non encore appariée de plus grande IoU,
  si cette IoU est ≥ 0,5 : vrai positif ;
- sinon, si elle recouvre une boîte « crowd » (iscrowd = 1) avec une IoU ≥ 0,5,
  elle est ignorée (ni vrai ni faux positif). Pour une boîte crowd, l'IoU est calculée
  comme dans COCOeval : intersection / aire de la prédiction ; une boîte crowd peut
  absorber plusieurs prédictions ;
- sinon : faux positif.
Les boîtes de référence non appariées, hors crowd, sont des faux négatifs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Box = tuple[float, float, float, float]  # x_min, y_min, x_max, y_max


def box_area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a: Box, b: Box) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, iw) * max(0.0, ih)


def iou(a: Box, b: Box) -> float:
    """Intersection sur union de deux boîtes (x_min, y_min, x_max, y_max) ; 0 si l'union est nulle."""
    inter = intersection(a, b)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def crowd_overlap(pred: Box, crowd: Box) -> float:
    """Recouvrement avec une boîte crowd, convention COCOeval : intersection / aire de la prédiction."""
    area = box_area(pred)
    return intersection(pred, crowd) / area if area > 0 else 0.0


@dataclass
class MatchResult:
    pred_status: list[str]  # pour chaque prédiction, dans l'ordre reçu : "tp", "fp" ou "ignored"
    pred_iou: list[float]  # IoU avec la boîte appariée (tp) ou meilleure IoU avec une boîte hors crowd (fp)
    pred_gt: list[int]  # indice de la boîte appariée, -1 sinon
    gt_matched: list[bool]  # pour chaque boîte de référence
    gt_crowd: list[bool]

    @property
    def fn(self) -> int:
        return sum(1 for m, c in zip(self.gt_matched, self.gt_crowd) if not m and not c)

    @property
    def tp(self) -> int:
        return self.pred_status.count("tp")

    @property
    def fp(self) -> int:
        return self.pred_status.count("fp")


def match(
    pred_boxes: list[Box],
    pred_scores: list[float],
    gt_boxes: list[Box],
    gt_crowd: list[bool] | None = None,
    iou_threshold: float = 0.5,
) -> MatchResult:
    """Appariement glouton par score décroissant (voir la docstring du module)."""
    gt_crowd = gt_crowd or [False] * len(gt_boxes)
    n_pred = len(pred_boxes)
    status, best_iou, assigned = ["fp"] * n_pred, [0.0] * n_pred, [-1] * n_pred
    matched = [False] * len(gt_boxes)
    regular = [j for j, c in enumerate(gt_crowd) if not c]
    crowd = [j for j, c in enumerate(gt_crowd) if c]

    for i in np.argsort(-np.asarray(pred_scores, dtype=np.float64), kind="stable"):
        p = pred_boxes[i]
        best, best_j = iou_threshold, -1
        for j in regular:
            v = iou(p, gt_boxes[j])
            best_iou[i] = max(best_iou[i], v)
            if not matched[j] and v >= best:
                best, best_j = v, j
        if best_j >= 0:
            matched[best_j] = True
            status[i], assigned[i], best_iou[i] = "tp", best_j, best
        elif any(crowd_overlap(p, gt_boxes[j]) >= iou_threshold for j in crowd):
            status[i] = "ignored"
    return MatchResult(status, best_iou, assigned, matched, list(gt_crowd))
