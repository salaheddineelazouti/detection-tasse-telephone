"""Paramètres du service, lus dans les variables d'environnement au démarrage.

Variables reconnues (valeur par défaut entre parenthèses) :
- MODEL_NAME (dfine_small) : clé du modèle dans le registre models/models.json ;
- MODELS_DIR (models/ à la racine du dépôt) : dossier du registre et des fichiers .onnx ;
- MODEL_PATH (vide) : chemin d'un fichier .onnx qui remplace celui du registre ;
- SCORE_THRESHOLD (seuil du registre pour ce modèle) : score minimal d'une détection renvoyée ;
- NUM_THREADS (min(8, nombre de processeurs logiques)) : threads ONNX Runtime pour une inférence ;
- MAX_UPLOAD_BYTES (10 Mio) : taille maximale du fichier reçu ;
- MAX_IMAGE_PIXELS (40 000 000) : nombre maximal de pixels (largeur x hauteur) ;
- MIN_IMAGE_SIDE (16) : côté minimal de l'image, en pixels.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = ROOT_DIR / "models"
REGISTRY_FILE = "models.json"

# Classes renvoyées par le service, dans l'ordre de l'énoncé
TARGET_LABELS = ("cup", "cell phone")

# Marge accordée à l'enveloppe multipart (en-têtes, délimiteurs) au-delà de MAX_UPLOAD_BYTES
MULTIPART_OVERHEAD_BYTES = 64 * 1024


@dataclass(frozen=True)
class ModelSpec:
    """Description d'un modèle exporté, telle qu'écrite dans models/models.json."""

    name: str
    onnx_file: str
    hf_repo: str
    revision: str
    input_height: int
    input_width: int
    resample: str
    rescale_factor: float
    id2label: dict[int, str]  # indice de sortie du modèle -> nom de classe (config Hugging Face)
    score_threshold: float
    onnx_sha256: str | None = None

    @property
    def num_classes(self) -> int:
        return len(self.id2label)

    @property
    def label_ids(self) -> dict[str, int]:
        """Indice de sortie de chaque classe de TARGET_LABELS, cherché par nom dans id2label."""
        return {name: next(k for k, v in self.id2label.items() if v == name) for name in TARGET_LABELS}

    @classmethod
    def from_dict(cls, name: str, d: dict) -> "ModelSpec":
        id2label = {int(k): v for k, v in d["id2label"].items()}
        for label in TARGET_LABELS:
            found = sum(v == label for v in id2label.values())
            if found != 1:
                raise ValueError(f"modèle {name} : classe « {label} » trouvée {found} fois dans id2label")
        return cls(
            name=name,
            onnx_file=d["onnx_file"],
            hf_repo=d["hf_repo"],
            revision=d["revision"],
            input_height=int(d["input_size"]["height"]),
            input_width=int(d["input_size"]["width"]),
            resample=d["preprocessing"]["resample"],
            rescale_factor=float(d["preprocessing"]["rescale_factor"]),
            id2label=id2label,
            score_threshold=float(d["score_threshold"]),
            onnx_sha256=d.get("onnx_sha256"),
        )


def load_registry(models_dir: Path = DEFAULT_MODELS_DIR) -> dict[str, dict]:
    """Contenu brut du registre models/models.json (clé = nom du modèle)."""
    with open(Path(models_dir) / REGISTRY_FILE, encoding="utf-8") as f:
        return json.load(f)["models"]


def load_model_spec(name: str, models_dir: Path = DEFAULT_MODELS_DIR) -> ModelSpec:
    registry = load_registry(models_dir)
    if name not in registry:
        raise KeyError(f"modèle inconnu : {name} (disponibles : {', '.join(sorted(registry))})")
    return ModelSpec.from_dict(name, registry[name])


def _env_number(name: str, default, kind: type, expected: str):
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    try:
        return kind(value)
    except ValueError:
        raise ValueError(f"variable d'environnement {name}={value!r} : {expected} attendu") from None


def _env_int(name: str, default: int) -> int:
    return _env_number(name, default, int, "nombre entier")


def _env_float(name: str, default: float | None) -> float | None:
    return _env_number(name, default, float, "nombre décimal avec un point (par exemple 0.5)")


@dataclass(frozen=True)
class Settings:
    model_name: str
    models_dir: Path
    model_path: Path | None
    score_threshold: float | None
    num_threads: int
    max_upload_bytes: int
    max_image_pixels: int
    min_image_side: int

    @property
    def max_request_bytes(self) -> int:
        return self.max_upload_bytes + MULTIPART_OVERHEAD_BYTES

    @classmethod
    def from_env(cls) -> "Settings":
        model_path = os.environ.get("MODEL_PATH", "").strip()
        return cls(
            model_name=os.environ.get("MODEL_NAME", "dfine_small").strip(),
            models_dir=Path(os.environ.get("MODELS_DIR", "").strip() or DEFAULT_MODELS_DIR),
            model_path=Path(model_path) if model_path else None,
            score_threshold=_env_float("SCORE_THRESHOLD", None),
            num_threads=_env_int("NUM_THREADS", min(8, os.cpu_count() or 1)),
            max_upload_bytes=_env_int("MAX_UPLOAD_BYTES", 10 * 1024 * 1024),
            max_image_pixels=_env_int("MAX_IMAGE_PIXELS", 40_000_000),
            min_image_side=_env_int("MIN_IMAGE_SIDE", 16),
        )
