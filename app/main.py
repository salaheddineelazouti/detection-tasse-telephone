"""Service HTTP FastAPI : POST /detect et GET /health.

Le modèle est chargé une seule fois, au démarrage du processus (gestionnaire lifespan),
puis partagé par toutes les requêtes via app.state.detector.

POST /detect est une fonction synchrone : FastAPI l'exécute dans son pool de threads,
ce qui laisse la boucle d'événements libre pendant l'inférence. Les inférences sont
sérialisées par le verrou du Detector ; le décodage des images reste parallèle.

La taille du corps de la requête est limitée par LimitRequestSize, avant la lecture du
formulaire multipart : refus sur l'en-tête Content-Length s'il est présent, sinon dès que
les octets reçus dépassent la limite (envoi par blocs, Transfer-Encoding: chunked).

Toutes les erreurs ont le même schéma JSON : {"error": {"code": ..., "message": ...}}.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.config import TARGET_LABELS, Settings
from app.detector import Detection, Detector
from app.imaging import ImageRejected, decode_image

logger = logging.getLogger("detection_service")

SCORE_DECIMALS = 4
BOX_DECIMALS = 2


class DetectionOut(BaseModel):
    # Literal construit depuis TARGET_LABELS : Literal["cup", "cell phone"]
    label: Literal[TARGET_LABELS]  # type: ignore[valid-type]
    score: float = Field(ge=0, le=1)
    box: list[float] = Field(min_length=4, max_length=4, description="[x_min, y_min, x_max, y_max] en pixels")


class DetectResponse(BaseModel):
    detections: list[DetectionOut]


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody


def error_response(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": {"code": code, "message": message}})


def file_too_large(settings: Settings) -> ImageRejected:
    return ImageRejected(413, "file_too_large", f"Fichier trop volumineux : {settings.max_upload_bytes / 2**20:g} Mio au maximum.")


class _BodyTooLarge(Exception):
    pass


class LimitRequestSize:
    """Middleware ASGI : réponse 413 file_too_large si le corps dépasse settings.max_request_bytes.

    Le contrôle porte sur l'en-tête Content-Length, puis sur les octets effectivement reçus.
    Au dépassement, la lecture du corps s'arrête ; la réponse que l'application aurait
    produite (erreur d'analyse du formulaire) est remplacée par la réponse 413.
    """

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        settings: Settings = scope["app"].state.settings
        limit = settings.max_request_bytes
        exc = file_too_large(settings)
        reject = error_response(exc.status_code, exc.code, exc.message)
        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > limit:
            await reject(scope, receive, send)
            return

        received, exceeded, started = 0, False, False

        async def counting_receive() -> Message:
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    exceeded = True
                    raise _BodyTooLarge
            return message

        async def guarded_send(message: Message) -> None:
            nonlocal started
            if exceeded:
                return
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, counting_receive, guarded_send)
        except Exception:
            if not exceeded:
                raise
        if exceeded and not started:
            await reject(scope, receive, send)


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_detector(request: Request) -> Detector:
    return request.app.state.detector


def _validation_message(exc: RequestValidationError) -> str:
    for err in exc.errors():
        loc = err.get("loc", ())
        if "image" in loc:
            if err.get("type") == "missing":
                return "Champ « image » absent : envoyer le fichier en multipart/form-data dans le champ image."
            return "Le champ « image » doit contenir un fichier."
    return "Requête invalide : envoyer une image en multipart/form-data dans le champ image."


def create_app(
    settings: Settings | None = None,
    detector_factory: Callable[[Settings], Detector] = Detector.from_settings,
) -> FastAPI:
    """Construit l'application. Les tests passent un detector_factory qui renvoie un faux détecteur."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not logging.getLogger().handlers:
            logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
        resolved = settings or Settings.from_env()
        app.state.settings = resolved
        t0 = time.perf_counter()
        app.state.detector = detector_factory(resolved)
        logger.info("modèle %s chargé en %.1f s", resolved.model_name, time.perf_counter() - t0)
        yield

    app = FastAPI(title="Détection cup / cell phone", version="1.0.0", lifespan=lifespan)

    app.add_middleware(LimitRequestSize)

    @app.exception_handler(ImageRejected)
    async def image_rejected_handler(request: Request, exc: ImageRejected):
        return error_response(exc.status_code, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        return error_response(400, "invalid_request", _validation_message(exc))

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException):
        messages = {
            400: ("invalid_request", "Corps de requête multipart illisible."),
            404: ("not_found", "Ressource inexistante : utiliser POST /detect ou GET /health."),
            405: ("method_not_allowed", "Méthode HTTP non acceptée pour cette ressource."),
        }
        code, message = messages.get(exc.status_code, ("http_error", str(exc.detail)))
        return error_response(exc.status_code, code, message)

    @app.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, exc: Exception):
        logger.exception("erreur interne")
        return error_response(500, "internal_error", "Erreur interne du service.")

    error_responses = {status: {"model": ErrorResponse} for status in (400, 413, 415)}

    async def single_image_part(request: Request) -> None:
        # Le formulaire est déjà analysé par FastAPI (résultat mis en cache dans la requête).
        if len((await request.form()).getlist("image")) > 1:
            raise ImageRejected(400, "invalid_request", "Un seul fichier attendu dans le champ image.")

    @app.post("/detect", response_model=DetectResponse, responses=error_responses,
              dependencies=[Depends(single_image_part)])
    def detect(
        image: UploadFile = File(..., description="Image JPEG ou PNG"),
        detector: Detector = Depends(get_detector),
        settings: Settings = Depends(get_settings),
    ) -> DetectResponse:
        t0 = time.perf_counter()
        # Limite exacte sur le fichier ; LimitRequestSize borne le corps entier avec une marge multipart.
        data = image.file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise file_too_large(settings)
        rgb = decode_image(data, settings.max_image_pixels, settings.min_image_side)
        # Second filtre sur les classes (postprocess filtre déjà) : garantit le contrat de sortie
        # quel que soit le détecteur injecté par create_app.
        detections: list[Detection] = [d for d in detector.predict(rgb) if d.label in TARGET_LABELS]
        logger.info("detect %dx%d : %d détections en %.1f ms", rgb.width, rgb.height, len(detections),
                    (time.perf_counter() - t0) * 1e3)
        return DetectResponse(
            detections=[
                DetectionOut(
                    label=d.label,
                    score=round(d.score, SCORE_DECIMALS),
                    box=[round(v, BOX_DECIMALS) for v in d.box],
                )
                for d in detections
            ]
        )

    @app.get("/health")
    def health(detector: Detector = Depends(get_detector)) -> dict:
        return {
            "status": "ok",
            "model": detector.spec.name,
            "score_threshold": detector.score_threshold,
            "num_threads": detector.num_threads,
        }

    return app


app = create_app()
