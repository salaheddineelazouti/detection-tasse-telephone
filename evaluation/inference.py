"""Inférence sur les images de l'évaluation, avec la même chaîne que le service.

Pour chaque image : lecture du fichier (hors chronométrage), puis chronométrage de
decode_image (décodage JPEG, validation, conversion RGB) et de Detector.predict_timed
(prétraitement, inférence ONNX Runtime, post-traitement). Les détections cup et
cell phone de score >= RAW_MIN_SCORE sont mises en cache dans results/raw/ : les métriques
se recalculent à tout seuil supérieur sans relancer le modèle.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from app.config import Settings
from app.detector import Detector
from app.imaging import decode_image
from evaluation.data import image_path
from evaluation.metrics import Prediction, Predictions

RAW_MIN_SCORE = 0.05


def run_inference(detector: Detector, ids: list[int], settings: Settings, warmup: int = 10, progress: bool = True) -> list[dict]:
    """Une entrée par image : taille, détections et durées en ms. Échauffement : avant la boucle,
    les `warmup` premières images passent une fois sans chronométrage ; la boucle chronomètre
    ensuite toutes les images, y compris celles-ci."""

    def process(image_id: int) -> dict:
        data = image_path(image_id).read_bytes()
        t0 = time.perf_counter()
        image = decode_image(data, settings.max_image_pixels, settings.min_image_side)
        t1 = time.perf_counter()
        detections, timings = detector.predict_timed(image, threshold=RAW_MIN_SCORE)
        t2 = time.perf_counter()
        return {
            "image_id": image_id,
            "width": image.width,
            "height": image.height,
            "timings_ms": {"decode_ms": (t1 - t0) * 1e3, **timings, "total_ms": (t2 - t0) * 1e3},
            "detections": [[d.label, d.score, *d.box] for d in detections],
        }

    for image_id in ids[:warmup]:
        process(image_id)
    records = []
    t_start = time.perf_counter()
    for n, image_id in enumerate(ids, 1):
        records.append(process(image_id))
        if progress and (n % 100 == 0 or n == len(ids)):
            print(f"  {n}/{len(ids)} images, {time.perf_counter() - t_start:.0f} s", file=sys.stderr, flush=True)
    return records


def write_raw(path: Path, records: list[dict], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"meta": meta}) + "\n")
        for r in records:
            f.write(json.dumps(r) + "\n")


def read_raw(path: Path) -> tuple[dict, list[dict]]:
    with open(path, encoding="utf-8") as f:
        meta = json.loads(f.readline())["meta"]
        records = [json.loads(line) for line in f if line.strip()]
    return meta, records


def to_predictions(records: list[dict]) -> Predictions:
    return {
        r["image_id"]: [Prediction(d[0], float(d[1]), (d[2], d[3], d[4], d[5])) for d in r["detections"]]
        for r in records
    }
