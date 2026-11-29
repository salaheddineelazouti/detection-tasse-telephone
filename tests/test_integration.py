"""Service complet avec le vrai modèle ONNX. Ignoré si models/dfine_small.onnx ou l'image COCO est absent."""

from __future__ import annotations

import dataclasses

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import DEFAULT_MODELS_DIR, Settings, load_model_spec
from app.main import create_app
from evaluation.data import image_path
from evaluation.matching import iou
from tests.helpers import encode

pytestmark = pytest.mark.integration

MODEL_NAME = "dfine_small"
# Image COCO 311303 (640 x 427) : une tasse, annotation bbox [353.28, 55.53, 269.03, 353.28] (x, y, w, h)
IMAGE_ID = 311303
GT_CUP = (353.28, 55.53, 353.28 + 269.03, 55.53 + 353.28)


def _model_available() -> bool:
    try:
        return (DEFAULT_MODELS_DIR / load_model_spec(MODEL_NAME).onnx_file).exists()
    except (OSError, KeyError):
        return False


requires_model = pytest.mark.skipif(not _model_available(), reason="models/dfine_small.onnx absent (scripts/export_onnx.py)")


@pytest.fixture(scope="module")
def real_client():
    settings = dataclasses.replace(
        Settings.from_env(), model_name=MODEL_NAME, models_dir=DEFAULT_MODELS_DIR, model_path=None, score_threshold=None
    )
    with TestClient(create_app(settings=settings)) as client:
        yield client


@pytest.mark.skipif(not image_path(IMAGE_ID).exists(), reason="images COCO absentes (scripts/download_coco.py)")
@requires_model
def test_cup_detected_on_coco_image(real_client):
    response = real_client.post("/detect", files={"image": ("cup.jpg", image_path(IMAGE_ID).read_bytes(), "image/jpeg")})
    assert response.status_code == 200
    cups = [d for d in response.json()["detections"] if d["label"] == "cup"]
    assert cups, response.json()
    assert max(iou(tuple(d["box"]), GT_CUP) for d in cups) >= 0.5
    for d in response.json()["detections"]:
        x_min, y_min, x_max, y_max = d["box"]
        assert 0 <= x_min <= x_max <= 640 and 0 <= y_min <= y_max <= 427


@requires_model
def test_uniform_image_gives_valid_empty_response(real_client):
    response = real_client.post("/detect", files={"image": ("gris.png", encode(Image.new("RGB", (500, 300), (128, 128, 128)), "PNG"), "image/png")})
    assert response.status_code == 200
    assert response.json() == {"detections": []}


@requires_model
def test_health_reports_registry_threshold(real_client):
    body = real_client.get("/health").json()
    assert body["model"] == MODEL_NAME
    assert body["score_threshold"] == load_model_spec(MODEL_NAME).score_threshold
