"""Contrat HTTP de POST /detect et GET /health, avec un faux détecteur (aucun modèle chargé)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from app.main import LimitRequestSize
from tests.helpers import TEST_SETTINGS, encode, noise_image, png_header_only


def post_image(client, data: bytes, filename: str = "image.jpg", content_type: str = "image/jpeg", field: str = "image"):
    return client.post("/detect", files={field: (filename, data, content_type)})


def assert_error(response, status: int, code: str):
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"code", "message"}
    assert body["error"]["code"] == code
    assert isinstance(body["error"]["message"], str) and body["error"]["message"]


# Réponses valides


def test_response_format(client):
    response = post_image(client, encode(noise_image(320, 240), "JPEG"))
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    body = response.json()
    assert set(body) == {"detections"}
    assert len(body["detections"]) == 2
    for det in body["detections"]:
        assert set(det) == {"label", "score", "box"}
        assert det["label"] in ("cup", "cell phone")
        assert isinstance(det["score"], float) and 0 <= det["score"] <= 1
        assert len(det["box"]) == 4 and all(isinstance(v, float) for v in det["box"])
        x_min, y_min, x_max, y_max = det["box"]
        assert x_min <= x_max and y_min <= y_max


def test_other_classes_are_not_returned(client):
    labels = [d["label"] for d in post_image(client, encode(noise_image(320, 240), "JPEG")).json()["detections"]]
    assert labels == ["cup", "cell phone"]


def test_boxes_in_received_image_coordinates(client, fake_detector):
    # Le faux détecteur place la tasse à (10 %, 20 %, 50 %, 60 %) de l'image qu'il reçoit :
    # les coordonnées renvoyées prouvent que l'image n'a pas été redimensionnée avant lui.
    gradient = Image.linear_gradient("L").resize((640, 360)).convert("RGB")  # PNG de quelques Ko
    response = post_image(client, encode(gradient, "PNG"), "a.png", "image/png")
    cup = response.json()["detections"][0]
    assert cup["box"] == [64.0, 72.0, 320.0, 216.0]
    assert fake_detector.received == [("RGB", (640, 360))]


def test_score_is_rounded(client):
    cup = post_image(client, encode(noise_image(320, 240), "JPEG")).json()["detections"][0]
    assert cup["score"] == 0.8765


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P"])
def test_png_modes_converted_to_rgb(client, fake_detector, mode):
    image = noise_image(64, 48, "RGBA" if mode == "RGBA" else "RGB")
    if mode in ("L", "P"):
        image = image.convert(mode)
    assert post_image(client, encode(image, "PNG"), "a.png", "image/png").status_code == 200
    assert fake_detector.received == [("RGB", (64, 48))]


@pytest.mark.parametrize("mode", ["L", "CMYK"])
def test_jpeg_modes_converted_to_rgb(client, fake_detector, mode):
    image = noise_image(64, 48).convert(mode)
    assert post_image(client, encode(image, "JPEG")).status_code == 200
    assert fake_detector.received == [("RGB", (64, 48))]


def test_sixteen_bit_png(client, fake_detector):
    # 32896 / 257 = 128 : la valeur 16 bits est ramenée sur 8 bits par division par 257
    image = Image.fromarray(np.full((40, 50), 32896, dtype=np.uint16))
    assert post_image(client, encode(image, "PNG"), "a.png", "image/png").status_code == 200
    assert fake_detector.received == [("RGB", (50, 40))]
    assert np.asarray(fake_detector.images[0])[0, 0].tolist() == [128, 128, 128]


def test_exif_orientation_is_not_applied(client, fake_detector):
    # Orientation 6 (rotation de 90°) : l'image est analysée dans la grille de pixels stockée (64 x 48),
    # qui est aussi le repère des boîtes renvoyées.
    exif = Image.Exif()
    exif[0x0112] = 6
    data = encode(noise_image(64, 48), "JPEG", exif=exif.tobytes())
    response = post_image(client, data)
    assert response.status_code == 200
    assert fake_detector.received == [("RGB", (64, 48))]
    assert response.json()["detections"][1]["box"] == [0.0, 0.0, 64.0, 48.0]


def test_format_detected_from_content_not_filename(client):
    # Un PNG envoyé avec un nom et un type JPEG est accepté : le contenu fait foi.
    assert post_image(client, encode(noise_image(64, 48), "PNG"), "photo.jpg", "image/jpeg").status_code == 200


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model"] == "fake"


# Requêtes mal formées


def test_missing_image_field(client):
    assert_error(client.post("/detect"), 400, "invalid_request")


def test_wrong_field_name(client):
    assert_error(post_image(client, encode(noise_image(64, 48), "JPEG"), field="file"), 400, "invalid_request")


def test_image_field_is_text(client):
    assert_error(client.post("/detect", data={"image": "pas un fichier"}), 400, "invalid_request")


def test_json_body(client):
    assert_error(client.post("/detect", json={"image": "abc"}), 400, "invalid_request")


def test_two_image_parts(client, fake_detector):
    jpeg = encode(noise_image(64, 48), "JPEG")
    files = [("image", ("a.jpg", jpeg, "image/jpeg")), ("image", ("b.jpg", jpeg, "image/jpeg"))]
    assert_error(client.post("/detect", files=files), 400, "invalid_request")
    assert fake_detector.received == []


# Contenu refusé


def test_empty_file(client):
    assert_error(post_image(client, b""), 400, "empty_file")


def test_text_file(client):
    assert_error(post_image(client, b"bonjour, ceci n'est pas une image", "a.txt", "text/plain"), 400, "invalid_image")


@pytest.mark.parametrize("fmt", ["GIF", "BMP", "WEBP", "TIFF"])
def test_other_formats_rejected(client, fmt):
    # Le nom et le type annoncés sont ceux d'un JPEG : le refus repose sur le contenu décodé.
    response = post_image(client, encode(noise_image(64, 48), fmt), "photo.jpg", "image/jpeg")
    assert_error(response, 415, "unsupported_format")
    assert fmt in response.json()["error"]["message"]


def test_truncated_jpeg(client):
    data = encode(noise_image(320, 240), "JPEG", quality=95)
    assert_error(post_image(client, data[: len(data) // 2]), 400, "invalid_image")


def test_jpeg_header_only(client):
    assert_error(post_image(client, encode(noise_image(320, 240), "JPEG")[:20]), 400, "invalid_image")


def test_upload_too_large_checked_in_endpoint(client):
    # Fichier juste au-dessus de la limite : la requête passe le contrôle Content-Length
    # (marge multipart) et le dépassement est détecté à la lecture du fichier.
    data = b"\xff\xd8\xff" + b"0" * TEST_SETTINGS.max_upload_bytes
    assert_error(post_image(client, data), 413, "file_too_large")


def test_upload_too_large_rejected_from_content_length(client):
    data = b"0" * (TEST_SETTINGS.max_request_bytes + 1)
    assert_error(post_image(client, data), 413, "file_too_large")


def test_declared_content_length_rejected_before_reading_body(client):
    # Corps d'un octet annoncé à 1 Go : le refus vient de l'en-tête, sans lecture du corps
    # (lu, ce corps donnerait une erreur 400 de formulaire illisible).
    headers = {"content-type": "multipart/form-data; boundary=B", "content-length": str(10**9)}
    assert_error(client.post("/detect", content=b"x", headers=headers), 413, "file_too_large")


def test_upload_without_content_length_is_bounded(client, fake_detector):
    # Envoi par blocs (Transfer-Encoding: chunked, pas de Content-Length) : la réception
    # s'arrête dès que la limite est dépassée.
    def body():
        yield b'--B\r\nContent-Disposition: form-data; name="image"; filename="a.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'
        for _ in range(10):
            yield b"0" * (TEST_SETTINGS.max_request_bytes // 4)
        yield b"\r\n--B--\r\n"

    response = client.post("/detect", content=body(), headers={"content-type": "multipart/form-data; boundary=B"})
    assert "content-length" not in response.request.headers
    assert_error(response, 413, "file_too_large")
    assert fake_detector.received == []


def test_body_reading_stops_once_limit_is_exceeded():
    # Middleware seul, sans Content-Length : l'application lirait 100 blocs de 100 000 octets ;
    # la lecture doit s'arrêter au premier bloc qui dépasse max_request_bytes, avec une réponse 413.
    chunk = 100_000
    calls = 0

    async def receive():
        nonlocal calls
        calls += 1
        return {"type": "http.request", "body": b"0" * chunk, "more_body": True}

    async def app(scope, receive, send):
        for _ in range(100):
            await receive()

    sent = []

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "headers": [], "app": SimpleNamespace(state=SimpleNamespace(settings=TEST_SETTINGS))}
    asyncio.run(LimitRequestSize(app)(scope, receive, send))
    assert calls == TEST_SETTINGS.max_request_bytes // chunk + 1
    assert sent[0]["type"] == "http.response.start" and sent[0]["status"] == 413


def test_same_message_for_both_size_checks(client):
    by_header = post_image(client, b"0" * (TEST_SETTINGS.max_request_bytes + 1)).json()
    by_endpoint = post_image(client, b"\xff\xd8\xff" + b"0" * TEST_SETTINGS.max_upload_bytes).json()
    assert by_header == by_endpoint


def test_too_many_pixels(client, fake_detector):
    # 2500 x 2000 = 5 Mpx > 4 Mpx autorisés ; image unie, donc fichier PNG de quelques Ko
    data = encode(Image.new("RGB", (2500, 2000)), "PNG")
    assert len(data) < TEST_SETTINGS.max_upload_bytes
    assert_error(post_image(client, data, "a.png", "image/png"), 413, "image_too_large")
    assert fake_detector.received == []


def test_pixel_limit_above_pillow_default(client, fake_detector):
    # 20000 x 20000 = 400 Mpx, au-delà de la limite propre à Pillow (89 Mpx) : même code et même
    # limite citée que pour toute image de plus de MAX_IMAGE_PIXELS.
    response = post_image(client, png_header_only(20_000, 20_000), "a.png", "image/png")
    assert_error(response, 413, "image_too_large")
    assert str(TEST_SETTINGS.max_image_pixels) in response.json()["error"]["message"]
    assert fake_detector.received == []


def test_image_too_small(client):
    assert_error(post_image(client, encode(noise_image(8, 100), "PNG"), "a.png", "image/png"), 400, "image_too_small")


# Erreurs hors /detect et erreurs internes


def test_unknown_route(client):
    assert_error(client.get("/inconnu"), 404, "not_found")


def test_wrong_method(client):
    assert_error(client.get("/detect"), 405, "method_not_allowed")


def test_internal_error_uses_error_schema(client, fake_detector):
    def broken(image):
        raise RuntimeError("panne simulée")

    fake_detector.predict = broken
    assert_error(post_image(client, encode(noise_image(64, 48), "JPEG")), 500, "internal_error")
