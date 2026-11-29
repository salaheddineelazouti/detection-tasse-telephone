"""Contrôle croisé avec pycocotools : AP50 par classe, vrais et faux positifs à un seuil donné.

L'AP50 (précision moyenne à IoU 0,5, interpolation COCO sur 101 points de rappel) résume
toute la courbe précision-rappel, indépendamment du seuil de confiance retenu.
Les décomptes de vrais et de faux positifs de COCOeval servent à vérifier evaluation/matching.py.
"""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from evaluation.data import ANNOTATION_FILE
from evaluation.metrics import Predictions


class CocoChecker:
    def __init__(self, annotation_file: Path = ANNOTATION_FILE):
        with contextlib.redirect_stdout(io.StringIO()):
            self.coco = COCO(str(annotation_file))

    def _evaluate(self, preds: Predictions, ids: list[int], coco_ids: dict[str, int]) -> COCOeval:
        results = [
            {
                "image_id": i,
                "category_id": coco_ids[p.label],
                "bbox": [p.box[0], p.box[1], p.box[2] - p.box[0], p.box[3] - p.box[1]],
                "score": p.score,
            }
            for i in ids
            for p in preds.get(i, [])
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            dt = self.coco.loadRes(results) if results else COCO()
            ev = COCOeval(self.coco, dt, iouType="bbox")
            ev.params.imgIds = list(ids)
            ev.params.catIds = sorted(coco_ids.values())
            ev.evaluate()
            ev.accumulate()
        return ev

    def ap50_and_counts(self, preds: Predictions, ids: list[int], coco_ids: dict[str, int], threshold: float) -> dict:
        """AP50 par classe (toutes tailles, 100 détections max par image), vrais et faux positifs de score >= threshold.

        Une détection appariée à une boîte crowd est ignorée par COCOeval : ni vrai ni faux positif.
        """
        ev = self._evaluate(preds, ids, coco_ids)
        t_index = int(np.argmin(np.abs(ev.params.iouThrs - 0.5)))
        area_all = ev.params.areaRngLbl.index("all")
        max_det = len(ev.params.maxDets) - 1
        out = {"ap50": {}, "tp_at_threshold": {}, "fp_at_threshold": {}}
        for k, cat in enumerate(ev.params.catIds):
            name = next(n for n, c in coco_ids.items() if c == cat)
            precision = ev.eval["precision"][t_index, :, k, area_all, max_det]
            valid = precision[precision > -1]
            out["ap50"][name] = float(valid.mean()) if valid.size else None
            tp = fp = 0
            for e in ev.evalImgs:
                if e is None or e["category_id"] != cat or e["aRng"] != ev.params.areaRng[area_all]:
                    continue
                matched = e["dtMatches"][t_index] > 0
                ignored = e["dtIgnore"][t_index].astype(bool)
                kept = ~ignored & (np.asarray(e["dtScores"]) >= threshold)
                tp += int(np.sum(matched & kept))
                fp += int(np.sum(~matched & kept))
            out["tp_at_threshold"][name] = tp
            out["fp_at_threshold"][name] = fp
        return out
