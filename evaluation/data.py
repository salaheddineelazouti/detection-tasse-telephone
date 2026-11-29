"""Chemins de l'évaluation, lecture de la sélection d'images, des annotations COCO et des splits dev/test."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from app.config import ROOT_DIR, TARGET_LABELS

SELECTION_FILE = ROOT_DIR / "selection_coco_val2017.txt"
COCO_DIR = ROOT_DIR / "data" / "coco"
ANNOTATION_FILE = COCO_DIR / "annotations" / "instances_val2017.json"
IMAGE_DIR = COCO_DIR / "val2017"
EVAL_DIR = Path(__file__).resolve().parent
SPLIT_DIR = EVAL_DIR / "splits"
CONFIG_FILE = EVAL_DIR / "configs.json"
FIGURES_FILE = EVAL_DIR / "figures.json"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"

# Seuils d'aire COCO (pixels) : petit < 32², moyen < 96², grand au-delà
SMALL_MAX_AREA = 32**2
MEDIUM_MAX_AREA = 96**2


def size_bucket(area: float) -> str:
    if area < SMALL_MAX_AREA:
        return "small"
    if area < MEDIUM_MAX_AREA:
        return "medium"
    return "large"


def image_path(image_id: int) -> Path:
    return IMAGE_DIR / f"{image_id:012d}.jpg"


def read_ids(path: Path) -> list[int]:
    ids = [int(line) for line in Path(path).read_text(encoding="utf-8").split()]
    if len(ids) != len(set(ids)):
        raise ValueError(f"identifiants en double dans {path}")
    return ids


def read_selection() -> list[int]:
    return read_ids(SELECTION_FILE)


def read_split(name: str) -> list[int]:
    return read_ids(SPLIT_DIR / f"{name}.txt")


@dataclass
class GroundTruthBox:
    box: tuple[float, float, float, float]  # x_min, y_min, x_max, y_max
    area: float  # champ « area » de COCO (aire du masque), utilisé pour les tranches de taille
    iscrowd: bool
    annotation_id: int


@dataclass
class ImageAnnotations:
    image_id: int
    width: int
    height: int
    targets: dict[str, list[GroundTruthBox]] = field(default_factory=dict)  # classes cibles uniquement
    others: list[tuple[str, tuple[float, float, float, float]]] = field(default_factory=list)  # autres classes

    @property
    def is_negative(self) -> bool:
        """Image sans aucune annotation cup ni cell phone (crowd comprises)."""
        return not any(self.targets[c] for c in TARGET_LABELS)

    def has(self, label: str) -> bool:
        return bool(self.targets[label])


def xywh_to_xyxy(b: list[float]) -> tuple[float, float, float, float]:
    x, y, w, h = b
    return (x, y, x + w, y + h)


def load_annotations(ids: list[int], annotation_file: Path = ANNOTATION_FILE) -> tuple[dict[int, ImageAnnotations], dict[str, int]]:
    """Annotations des images demandées et identifiants COCO des classes cibles (cherchés par nom)."""
    with open(annotation_file, encoding="utf-8") as f:
        coco = json.load(f)
    names = {c["id"]: c["name"] for c in coco["categories"]}
    coco_ids = {name: cid for cid, name in names.items() if name in TARGET_LABELS}
    if set(coco_ids) != set(TARGET_LABELS):
        raise ValueError(f"catégories cibles absentes du fichier d'annotations : {coco_ids}")
    wanted = set(ids)
    images = {
        im["id"]: ImageAnnotations(im["id"], im["width"], im["height"], {c: [] for c in TARGET_LABELS})
        for im in coco["images"]
        if im["id"] in wanted
    }
    missing = wanted - set(images)
    if missing:
        raise ValueError(f"{len(missing)} images absentes des annotations : {sorted(missing)[:10]}")
    for a in coco["annotations"]:
        im = images.get(a["image_id"])
        if im is None:
            continue
        name = names[a["category_id"]]
        box = xywh_to_xyxy(a["bbox"])
        if name in TARGET_LABELS:
            im.targets[name].append(GroundTruthBox(box, float(a["area"]), bool(a.get("iscrowd", 0)), a["id"]))
        else:
            im.others.append((name, box))
    return images, coco_ids
