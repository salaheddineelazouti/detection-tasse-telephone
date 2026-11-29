"""Décodage et validation de l'image reçue.

Le format est déterminé par Pillow à partir du contenu du fichier, jamais par le nom
du fichier ni par l'en-tête Content-Type. L'orientation EXIF n'est pas appliquée :
l'image est analysée dans la grille de pixels stockée dans le fichier (largeur et
hauteur de l'en-tête), qui est aussi le repère des annotations COCO.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, UnidentifiedImageError

# Le nombre de pixels est contrôlé par decode_image (paramètre max_pixels) à partir de l'en-tête,
# avant tout décodage. La limite globale de Pillow (89 478 485 pixels) est désactivée pour
# qu'une seule limite, celle du service, s'applique et figure dans le message d'erreur.
Image.MAX_IMAGE_PIXELS = None

# MPO : JPEG multi-images produit par certains appareils photo ; la première image est un JPEG standard.
ACCEPTED_FORMATS = {"JPEG": "JPEG", "MPO": "JPEG", "PNG": "PNG"}

# Modes Pillow des PNG en niveaux de gris sur 16 bits
_SIXTEEN_BIT_MODES = {"I", "I;16", "I;16B", "I;16L"}


class ImageRejected(Exception):
    """Entrée refusée : code HTTP, code d'erreur court et message pour le client."""

    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def to_rgb(image: Image.Image) -> Image.Image:
    """Convertit en RGB 8 bits. Le canal alpha est ignoré."""
    if image.mode == "RGB":
        return image
    if image.mode in _SIXTEEN_BIT_MODES:
        values = np.asarray(image, dtype=np.float64) / 257.0
        image = Image.fromarray(np.clip(np.rint(values), 0, 255).astype(np.uint8), mode="L")
    return image.convert("RGB")


def decode_image(data: bytes, max_pixels: int, min_side: int) -> Image.Image:
    """Décode un JPEG ou un PNG et renvoie une image RGB entièrement chargée.

    Lève ImageRejected pour un fichier vide, illisible, tronqué, d'un autre format,
    trop grand (en pixels) ou trop petit.
    """
    if not data:
        raise ImageRejected(400, "empty_file", "Le fichier reçu est vide.")
    try:
        image = Image.open(io.BytesIO(data))  # lit l'en-tête seulement
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageRejected(400, "invalid_image", "Le fichier n'est pas une image lisible.") from exc

    fmt = ACCEPTED_FORMATS.get(image.format or "")
    if fmt is None:
        raise ImageRejected(
            415, "unsupported_format", f"Format {image.format or 'inconnu'} non accepté : JPEG ou PNG uniquement."
        )
    width, height = image.size
    if width * height > max_pixels:
        raise ImageRejected(
            413,
            "image_too_large",
            f"Image de {width}x{height} pixels : le maximum est {max_pixels} pixels (largeur x hauteur).",
        )
    if min(width, height) < min_side:
        raise ImageRejected(
            400, "image_too_small", f"Image de {width}x{height} pixels : chaque côté doit faire au moins {min_side} pixels."
        )
    try:
        image.load()
        return to_rgb(image)
    except (OSError, SyntaxError, ValueError) as exc:
        raise ImageRejected(400, "invalid_image", f"Image {fmt} illisible ou tronquée.") from exc
