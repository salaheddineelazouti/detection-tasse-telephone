"""Registre des modèles (models/models.json) et lecture des variables d'environnement."""

from __future__ import annotations

import json

import pytest

from app.config import TARGET_LABELS, ModelSpec, Settings, load_model_spec, load_registry
from evaluation.data import ANNOTATION_FILE

REGISTRY = load_registry()


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_registry_class_mapping(name):
    # Les indices de sortie du modèle sont contigus (0 à 79) : un identifiant de catégorie COCO
    # (1 à 90, avec des trous) ne peut pas y figurer.
    spec = load_model_spec(name)
    assert sorted(spec.id2label) == list(range(spec.num_classes))
    for label in TARGET_LABELS:
        assert spec.id2label[spec.label_ids[label]] == label


@pytest.mark.skipif(not ANNOTATION_FILE.exists(), reason="annotations COCO absentes (scripts/download_coco.py)")
@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_target_indices_follow_coco_categories(name):
    # Indice k du modèle = k-ième catégorie COCO par identifiant croissant (cup : id 47 -> 41,
    # cell phone : id 77 -> 67). Six noms de la config Hugging Face diffèrent de COCO
    # (motorbike, aeroplane, sofa, pottedplant, diningtable, tvmonitor) ; les classes cibles sont identiques.
    with open(ANNOTATION_FILE, encoding="utf-8") as f:
        coco_names = [c["name"] for c in sorted(json.load(f)["categories"], key=lambda c: c["id"])]
    spec = load_model_spec(name)
    assert spec.num_classes == len(coco_names)
    for label in TARGET_LABELS:
        assert spec.label_ids[label] == coco_names.index(label)


def test_missing_target_class_is_rejected():
    entry = dict(REGISTRY["dfine_small"])
    entry["id2label"] = {k: v for k, v in entry["id2label"].items() if v != "cup"}
    with pytest.raises(ValueError, match="cup"):
        ModelSpec.from_dict("test", entry)


def test_invalid_environment_value_names_the_variable(monkeypatch):
    monkeypatch.setenv("SCORE_THRESHOLD", "0,3")
    with pytest.raises(ValueError, match="SCORE_THRESHOLD"):
        Settings.from_env()


def test_environment_values_are_read(monkeypatch):
    monkeypatch.setenv("MODEL_NAME", "dfine_nano")
    monkeypatch.setenv("SCORE_THRESHOLD", "0.3")
    monkeypatch.setenv("NUM_THREADS", "4")
    settings = Settings.from_env()
    assert (settings.model_name, settings.score_threshold, settings.num_threads) == ("dfine_nano", 0.3, 4)
