"""Liste des faux positifs (FP) et faux négatifs (FN) au seuil retenu, pour l'analyse d'erreurs.

Catégories de FP, inspirées de TIDE (Bolya et al., 2020) et testées dans cet ordre :
- duplicate : IoU >= 0,5 avec une boîte de référence de la même classe déjà appariée ;
- localization : meilleure IoU avec une boîte de la même classe entre 0,1 et 0,5 ;
- confusion : IoU >= 0,5 avec une boîte de référence d'une autre classe COCO (other_label) ;
- background : aucun des cas précédents.
Pour un FN, best_score_below_threshold est le meilleur score d'une prédiction de la même
classe d'IoU >= 0,5 avec la boîte manquée, parmi les prédictions sous le seuil (cache, score >= 0,05) :
une valeur non vide signifie que le modèle a vu l'objet avec un score trop faible.

Colonnes area et size_bucket : pour un FN, champ « area » de l'annotation COCO (aire du masque),
comme pour le rappel par taille ; pour un FP, aire de la boîte prédite (pas de masque).
"""

from __future__ import annotations

import csv
from pathlib import Path

from app.config import TARGET_LABELS
from evaluation.data import ImageAnnotations, size_bucket
from evaluation.matching import box_area, iou
from evaluation.metrics import IOU_THRESHOLD, Predictions, match_image

LOCALIZATION_MIN_IOU = 0.1

COLUMNS = [
    "image_id", "split", "negative_image", "label", "error", "score", "iou", "fp_type", "other_label",
    "other_iou", "area", "size_bucket", "best_score_below_threshold", "x_min", "y_min", "x_max", "y_max",
]


def _other_overlap(ann: ImageAnnotations, label: str, box) -> tuple[str, float]:
    """Classe et IoU de la boîte de référence d'une autre classe qui recouvre le plus la prédiction."""
    candidates = list(ann.others)
    candidates += [(other, g.box) for other in TARGET_LABELS if other != label for g in ann.targets[other]]
    best = ("", 0.0)
    for name, b in candidates:
        v = iou(box, b)
        if v > best[1]:
            best = (name, v)
    return best


def error_rows(images: dict[int, ImageAnnotations], preds: Predictions, ids: list[int], split_of: dict[int, str], threshold: float) -> list[dict]:
    rows = []
    for i in ids:
        ann = images[i]
        for label in TARGET_LABELS:
            ps, r = match_image(ann, preds.get(i, []), label, threshold)
            gts = ann.targets[label]
            base = {"image_id": i, "split": split_of[i], "negative_image": int(ann.is_negative), "label": label}
            for p, status, best_iou in zip(ps, r.pred_status, r.pred_iou):
                if status != "fp":
                    continue
                other_label, other_iou = _other_overlap(ann, label, p.box)
                if best_iou >= IOU_THRESHOLD:
                    fp_type = "duplicate"
                elif best_iou >= LOCALIZATION_MIN_IOU:
                    fp_type = "localization"
                elif other_iou >= IOU_THRESHOLD:
                    fp_type = "confusion"
                else:
                    fp_type = "background"
                area = box_area(p.box)
                rows.append({
                    **base, "error": "FP", "score": round(p.score, 4), "iou": round(best_iou, 3), "fp_type": fp_type,
                    "other_label": other_label, "other_iou": round(other_iou, 3), "area": round(area, 1),
                    "size_bucket": size_bucket(area), "best_score_below_threshold": "",
                    **dict(zip(("x_min", "y_min", "x_max", "y_max"), (round(v, 1) for v in p.box))),
                })
            below = [p for p in preds.get(i, []) if p.label == label and p.score < threshold]
            for g, matched in zip(gts, r.gt_matched):
                if matched or g.iscrowd:
                    continue
                best_kept = max((iou(p.box, g.box) for p in ps), default=0.0)
                hidden = [p.score for p in below if iou(p.box, g.box) >= IOU_THRESHOLD]
                rows.append({
                    **base, "error": "FN", "score": "", "iou": round(best_kept, 3), "fp_type": "",
                    "other_label": "", "other_iou": "", "area": round(g.area, 1), "size_bucket": size_bucket(g.area),
                    "best_score_below_threshold": round(max(hidden), 4) if hidden else "",
                    **dict(zip(("x_min", "y_min", "x_max", "y_max"), (round(v, 1) for v in g.box))),
                })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict], split: str | None = None) -> dict:
    """Effectifs par classe : FP par catégorie, FN par taille et part des FN vus sous le seuil."""
    rows = [r for r in rows if split is None or r["split"] == split]
    out = {}
    for label in TARGET_LABELS:
        fp = [r for r in rows if r["label"] == label and r["error"] == "FP"]
        fn = [r for r in rows if r["label"] == label and r["error"] == "FN"]
        out[label] = {
            "fp_by_type": {t: sum(r["fp_type"] == t for r in fp) for t in ("duplicate", "localization", "confusion", "background")},
            "fn_by_size": {b: sum(r["size_bucket"] == b for r in fn) for b in ("small", "medium", "large")},
            "fn_with_detection_below_threshold": sum(r["best_score_below_threshold"] != "" for r in fn),
            "fn": len(fn),
            "fp": len(fp),
        }
    return out
