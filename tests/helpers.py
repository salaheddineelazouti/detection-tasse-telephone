"""Outils communs aux tests : réglages du service de test, faux détecteur et images générées en mémoire."""

from __future__ import annotations

import io
import struct
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from app.config import Settings
from app.detector import Detection

TEST_SETTINGS = Settings(
    model_name="fake",
    models_dir=Path("."),
    model_path=None,
    score_threshold=None,
    num_threads=1,
    max_upload_bytes=200_000,
    max_image_pixels=4_000_000,
    min_image_side=16,
)


class FakeDetector:
    """Renvoie des boîtes définies en fraction de la taille de l'image reçue, plus une classe hors cible."""

    spec = SimpleNamespace(name="fake")
    score_threshold = 0.5
    num_threads = 1

    def __init__(self):
        self.received: list[tuple[str, tuple[int, int]]] = []
        self.images: list[Image.Image] = []

    def predict(self, image: Image.Image) -> list[Detection]:
        self.received.append((image.mode, image.size))
        self.images.append(image)
        w, h = image.size
        return [
            Detection("cup", 0.876543, (0.1 * w, 0.2 * h, 0.5 * w, 0.6 * h)),
            Detection("dog", 0.95, (0.0, 0.0, w / 2, h / 2)),
            Detection("cell phone", 0.61, (0.0, 0.0, float(w), float(h))),
        ]


def encode(image: Image.Image, fmt: str, **kwargs) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format=fmt, **kwargs)
    return buf.getvalue()


def noise_image(width: int, height: int, mode: str = "RGB", seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    channels = {"RGB": 3, "RGBA": 4}.get(mode)
    shape = (height, width, channels) if channels else (height, width)
    return Image.fromarray(rng.integers(0, 256, size=shape, dtype=np.uint8), mode=mode)


def png_header_only(width: int, height: int) -> bytes:
    """PNG dont l'en-tête IHDR annonce width x height, sans données d'image (quelques dizaines d'octets)."""

    def chunk(kind: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8 bits, RGB
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IEND", b"")
