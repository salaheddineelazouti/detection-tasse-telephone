"""Fixtures communes : faux détecteur et client HTTP de test (aucun modèle chargé)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.helpers import TEST_SETTINGS, FakeDetector


@pytest.fixture
def fake_detector() -> FakeDetector:
    return FakeDetector()


@pytest.fixture
def client(fake_detector):
    app = create_app(settings=TEST_SETTINGS, detector_factory=lambda settings: fake_detector)
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c
