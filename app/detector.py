"""Détecteur D-FINE exporté en ONNX, exécuté par ONNX Runtime sur CPU.

Le prétraitement et le post-traitement reproduisent ceux du processeur d'images
Hugging Face de D-FINE (RTDetrImageProcessor) en NumPy et Pillow, sans PyTorch :
- prétraitement : redimensionnement à 640 x 640 sans conserver le rapport d'aspect,
  interpolation bilinéaire, valeurs divisées par 255, pas de normalisation par
  moyenne et écart-type ;
- post-traitement : sigmoïde sur les logits, sélection des Q meilleurs couples
  (requête d'objet, classe) parmi Q x C (Q = 300 requêtes d'objet, C = 80 classes), conversion
  (cx, cy, w, h) normalisé -> (x_min, y_min, x_max, y_max) en pixels de l'image reçue.
Deux écarts voulus avec Hugging Face :
- une détection est gardée si score >= seuil (Hugging Face : score > seuil) ;
- les boîtes sont rognées aux bords de l'image, ce que Hugging Face ne fait pas.
Le service ne garde que les classes de TARGET_LABELS (cup et cell phone).
"""

from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from app.config import ModelSpec, Settings, load_model_spec

_RESAMPLE = {"bilinear": Image.Resampling.BILINEAR, "bicubic": Image.Resampling.BICUBIC}


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]  # x_min, y_min, x_max, y_max en pixels


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Sigmoïde sans dépassement de capacité pour les grandes valeurs négatives."""
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def preprocess(image: Image.Image, height: int, width: int, rescale_factor: float, resample: str = "bilinear") -> np.ndarray:
    """Image RGB -> tenseur float32 (1, 3, height, width)."""
    resized = image.resize((width, height), resample=_RESAMPLE[resample])
    array = np.asarray(resized, dtype=np.float32) * np.float32(rescale_factor)
    return np.ascontiguousarray(array.transpose(2, 0, 1)[None])


def postprocess(
    logits: np.ndarray,
    boxes: np.ndarray,
    image_width: int,
    image_height: int,
    label_ids: dict[str, int],
    threshold: float,
) -> list[Detection]:
    """Sorties brutes du modèle -> détections des classes de label_ids, score >= threshold.

    logits : (1, Q, C) ; boxes : (1, Q, 4) au format (cx, cy, w, h) normalisé dans [0, 1].
    La sélection des Q meilleurs couples (requête d'objet, classe) est celle de
    RTDetrImageProcessor.post_process_object_detection (use_focal_loss=True).
    Résultat trié par score décroissant.
    """
    logits, boxes = logits[0], boxes[0]
    num_queries, num_classes = logits.shape
    scores = sigmoid(logits.astype(np.float32)).reshape(-1)
    top = np.argpartition(scores, -num_queries)[-num_queries:]
    top_labels, top_queries = top % num_classes, top // num_classes

    names = {class_id: name for name, class_id in label_ids.items()}
    keep = np.isin(top_labels, list(names)) & (scores[top] >= threshold)
    top, top_labels, top_queries = top[keep], top_labels[keep], top_queries[keep]

    cx, cy, w, h = boxes[top_queries].astype(np.float64).T
    scale = np.array([image_width, image_height, image_width, image_height], dtype=np.float64)
    xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1) * scale
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, image_width)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, image_height)

    order = np.argsort(-scores[top], kind="stable")
    return [
        Detection(label=names[int(top_labels[i])], score=float(scores[top[i]]), box=tuple(float(v) for v in xyxy[i]))
        for i in order
    ]


class Detector:
    """Session ONNX Runtime chargée une fois, utilisée pour toutes les requêtes HTTP.

    Les appels à la session sont sérialisés par un verrou : deux requêtes HTTP simultanées
    n'exécutent pas deux inférences en parallèle, qui se partageraient les mêmes cœurs.
    """

    def __init__(self, spec: ModelSpec, model_path: Path, num_threads: int, score_threshold: float | None = None):
        self.spec = spec
        self.model_path = Path(model_path)
        self.num_threads = num_threads
        self.score_threshold = spec.score_threshold if score_threshold is None else score_threshold

        options = ort.SessionOptions()
        options.intra_op_num_threads = num_threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session = ort.InferenceSession(str(self.model_path), options, providers=["CPUExecutionProvider"])
        self._lock = threading.Lock()
        self._check_io()

    @classmethod
    def from_settings(cls, settings: Settings) -> "Detector":
        spec = load_model_spec(settings.model_name, settings.models_dir)
        path = settings.model_path or settings.models_dir / spec.onnx_file
        if not path.exists():
            raise FileNotFoundError(f"fichier ONNX absent : {path} (lancer scripts/export_onnx.py)")
        if settings.model_path is None and spec.onnx_sha256 and sha256_file(path) != spec.onnx_sha256:
            raise ValueError(f"SHA-256 de {path} différent de celui du registre : réexporter le modèle")
        return cls(spec, path, settings.num_threads, settings.score_threshold)

    def _check_io(self) -> None:
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        expected_input = [1, 3, self.spec.input_height, self.spec.input_width]
        if len(inputs) != 1 or list(inputs[0].shape) != expected_input:
            raise ValueError(f"entrée ONNX inattendue : {[(i.name, i.shape) for i in inputs]}, attendu {expected_input}")
        names = [o.name for o in outputs]
        if names != ["logits", "pred_boxes"] or outputs[0].shape[-1] != self.spec.num_classes:
            raise ValueError(f"sorties ONNX inattendues : {[(o.name, o.shape) for o in outputs]}")
        self._input_name = inputs[0].name

    def infer(self, pixel_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            logits, boxes = self.session.run(None, {self._input_name: pixel_values})
        return logits, boxes

    def predict_timed(self, image: Image.Image, threshold: float | None = None) -> tuple[list[Detection], dict[str, float]]:
        """Détections et durées (ms) du prétraitement, de l'inférence et du post-traitement."""
        threshold = self.score_threshold if threshold is None else threshold
        t0 = time.perf_counter()
        pixel_values = preprocess(image, self.spec.input_height, self.spec.input_width, self.spec.rescale_factor, self.spec.resample)
        t1 = time.perf_counter()
        logits, boxes = self.infer(pixel_values)
        t2 = time.perf_counter()
        detections = postprocess(logits, boxes, image.width, image.height, self.spec.label_ids, threshold)
        t3 = time.perf_counter()
        timings = {"preprocess_ms": (t1 - t0) * 1e3, "inference_ms": (t2 - t1) * 1e3, "postprocess_ms": (t3 - t2) * 1e3}
        return detections, timings

    def predict(self, image: Image.Image, threshold: float | None = None) -> list[Detection]:
        return self.predict_timed(image, threshold)[0]
