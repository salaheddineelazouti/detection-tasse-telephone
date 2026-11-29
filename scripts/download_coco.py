"""Téléchargement et vérification du sous-ensemble COCO val2017 utilisé pour l'évaluation.

Étapes :
1. lecture de la liste d'identifiants d'images (selection_coco_val2017.txt) ;
2. téléchargement de l'archive officielle des annotations
   (annotations_trainval2017.zip) et extraction du seul fichier
   annotations/instances_val2017.json ;
3. téléchargement de chaque image listée depuis http://images.cocodataset.org/val2017/ ;
4. vérifications : nombre d'images, décodage JPEG complet par Pillow, dimensions conformes
   aux annotations, nombre d'images contenant une classe cible (563 attendues) ou aucune (200) ;
5. écriture d'un manifeste (empreintes SHA-256) et d'un fichier de statistiques.

Utilisation :
    python scripts/download_coco.py
    python scripts/download_coco.py --verify-only

Dépendances : requirements.txt (Pillow).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import TARGET_LABELS  # noqa: E402
from app.detector import sha256_file  # noqa: E402
from evaluation.data import SELECTION_FILE, read_ids, size_bucket  # noqa: E402

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ANN_ZIP_NAME = "annotations_trainval2017.zip"
ANN_MEMBER = "annotations/instances_val2017.json"
IMG_URL = "http://images.cocodataset.org/val2017/{:012d}.jpg"
IMG_NAME = "{:012d}.jpg"

# Effectifs attendus selon l'énoncé (boîtes crowd comprises)
EXPECTED_WITH_TARGET = 563
EXPECTED_WITHOUT_TARGET = 200

USER_AGENT = "coco-subset-downloader/1.0"


def download(url: str, dest: Path, retries: int = 5, timeout: float = 60.0, progress: bool = False) -> None:
    """Télécharge url vers dest : écriture dans un fichier temporaire puis renommage.

    Nouvelles tentatives avec attente exponentielle (1 s, 2 s, 4 s...).
    """
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
                total = int(resp.headers.get("Content-Length") or 0)
                done, last = 0, 0.0
                while block := resp.read(1 << 20):
                    f.write(block)
                    done += len(block)
                    if progress and total and time.monotonic() - last > 2:
                        last = time.monotonic()
                        print(f"  {done / 2**20:7.1f} / {total / 2**20:.1f} Mio", flush=True)
                if total and done != total:
                    raise IOError(f"taille reçue {done} octets, attendue {total}")
            os.replace(tmp, dest)
            return
        except (urllib.error.URLError, IOError, TimeoutError) as exc:
            tmp.unlink(missing_ok=True)
            if attempt == retries - 1:
                raise RuntimeError(f"échec du téléchargement de {url} : {exc}") from exc
            time.sleep(2 ** attempt)


def check_image(path: Path, expected_wh: tuple[int, int]) -> str | None:
    """Renvoie None si le JPEG se décode entièrement aux dimensions attendues, sinon un message d'erreur."""
    try:
        with Image.open(path) as im:
            if im.format != "JPEG":
                return f"format {im.format}, JPEG attendu"
            im.load()
            size = im.size
    except Exception as exc:  # noqa: BLE001
        return f"JPEG invalide : {exc}"
    return None if size == expected_wh else f"dimensions {size} différentes des annotations {expected_wh}"


def ensure_annotations(out_dir: Path, verify_only: bool) -> tuple[Path, Path]:
    """Télécharge l'archive des annotations si absente et extrait instances_val2017.json."""
    zip_path = out_dir / ANN_ZIP_NAME
    json_path = out_dir / ANN_MEMBER
    if not zip_path.exists():
        if verify_only:
            raise FileNotFoundError(zip_path)
        print(f"Téléchargement de {ANN_URL}", flush=True)
        download(ANN_URL, zip_path, timeout=120, progress=True)
    else:
        print(f"Archive présente : {zip_path}")
    if not json_path.exists():
        if verify_only:
            raise FileNotFoundError(json_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = json_path.with_name(json_path.name + ".part")
        with zipfile.ZipFile(zip_path) as zf, zf.open(ANN_MEMBER) as src, open(tmp, "wb") as dst:
            while block := src.read(1 << 20):
                dst.write(block)
        os.replace(tmp, json_path)
        print(f"Extrait : {json_path}")
    return zip_path, json_path


def download_images(ids: list[int], img_dir: Path, workers: int) -> list[str]:
    """Télécharge les images manquantes en parallèle ; renvoie la liste des échecs."""
    img_dir.mkdir(parents=True, exist_ok=True)
    todo = [i for i in ids if not (img_dir / IMG_NAME.format(i)).exists()]
    print(f"Images : {len(ids) - len(todo)} déjà présentes, {len(todo)} à télécharger", flush=True)
    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(download, IMG_URL.format(i), img_dir / IMG_NAME.format(i)): i for i in todo}
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                fut.result()
            except Exception as exc:  # noqa: BLE001
                failures.append(f"{futures[fut]} : {exc}")
            if n % 100 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}", flush=True)
    return failures


def compute_stats(ids: list[int], coco: dict, categories: dict[int, str]) -> dict:
    """Images et boîtes des classes cibles sur les images sélectionnées (tranches de taille COCO)."""
    id_set = set(ids)
    labels_with_crowd = {i: set() for i in ids}
    labels_without_crowd = {i: set() for i in ids}
    boxes = {name: Counter() for name in TARGET_LABELS}
    for ann in coco["annotations"]:
        name = categories.get(ann["category_id"])
        if ann["image_id"] not in id_set or name is None:
            continue
        labels_with_crowd[ann["image_id"]].add(name)
        if ann.get("iscrowd", 0):
            boxes[name]["crowd"] += 1
            continue
        labels_without_crowd[ann["image_id"]].add(name)
        boxes[name]["non_crowd"] += 1
        boxes[name][size_bucket(ann["area"])] += 1

    def image_counts(labels: dict[int, set]) -> dict:
        return {
            **{f"with_{name.replace(' ', '_')}": sum(name in s for s in labels.values()) for name in TARGET_LABELS},
            "with_all_targets": sum(len(s) == len(TARGET_LABELS) for s in labels.values()),
            "with_any_target": sum(bool(s) for s in labels.values()),
            "without_target": sum(not s for s in labels.values()),
        }

    return {
        "images": len(ids),
        "images_crowd_included": image_counts(labels_with_crowd),
        "images_crowd_excluded": image_counts(labels_without_crowd),
        "boxes_per_class": {name: {k: c[k] for k in ("non_crowd", "crowd", "small", "medium", "large")} for name, c in boxes.items()},
        "size_buckets": "COCO : small < 32x32, medium < 96x96, large au-delà (champ area de l'annotation)",
    }


def main() -> int:
    # Sortie console en UTF-8 (console Windows en cp1252 par défaut)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Téléchargement et vérification du sous-ensemble COCO val2017.")
    parser.add_argument("--selection", type=Path, default=SELECTION_FILE,
                        help="fichier des identifiants d'images (un par ligne)")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "coco",
                        help="dossier de sortie (défaut : data/coco)")
    parser.add_argument("--workers", type=int, default=16, help="nombre de téléchargements simultanés")
    parser.add_argument("--verify-only", action="store_true",
                        help="aucun téléchargement : vérifie les fichiers présents et le manifeste")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "val2017"
    errors: list[str] = []

    # 1. Liste des images
    ids = read_ids(args.selection)
    print(f"{len(ids)} identifiants lus dans {args.selection}")

    # 2. Annotations
    zip_path, json_path = ensure_annotations(out_dir, args.verify_only)
    zip_sha, json_sha = sha256_file(zip_path), sha256_file(json_path)
    with open(json_path, encoding="utf-8") as f:
        coco = json.load(f)
    images_info = {im["id"]: im for im in coco["images"]}
    missing_ann = [i for i in ids if i not in images_info]
    if missing_ann:
        errors.append(f"{len(missing_ann)} identifiants absents de instances_val2017.json : {missing_ann[:10]}")
    categories = {c["id"]: c["name"] for c in coco["categories"] if c["name"] in TARGET_LABELS}
    if sorted(categories.values()) != sorted(TARGET_LABELS):
        errors.append(f"catégories cibles trouvées : {categories}, attendues : {TARGET_LABELS}")

    # 3. Images
    if not args.verify_only:
        errors += download_images(ids, img_dir, args.workers)

    # 4. Vérification des images
    present = [i for i in ids if (img_dir / IMG_NAME.format(i)).exists()]
    if len(present) != len(ids):
        errors.append(f"{len(ids) - len(present)} images manquantes sur {len(ids)}")
    manifest_path = out_dir / "manifest.json"
    old_manifest = {}
    if args.verify_only and manifest_path.exists():
        old_manifest = {e["id"]: e["sha256"] for e in json.loads(manifest_path.read_text(encoding="utf-8"))["images"]}

    def verify(i: int) -> tuple[int, str, str | None]:
        p = img_dir / IMG_NAME.format(i)
        info = images_info.get(i)
        err = check_image(p, (info["width"], info["height"])) if info else "absente des annotations"
        return i, sha256_file(p), err

    entries = {}
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        for i, sha, err in pool.map(verify, present):
            entries[i] = sha
            if err:
                errors.append(f"{IMG_NAME.format(i)} : {err}")
            if old_manifest and old_manifest.get(i) != sha:
                errors.append(f"{IMG_NAME.format(i)} : SHA-256 différent du manifeste")
    print(f"{len(present)} images vérifiées")

    stats = compute_stats(ids, coco, categories)
    for key in ("images_crowd_included", "images_crowd_excluded"):
        c = stats[key]
        print(f"[{key}] avec cible : {c['with_any_target']}, sans cible : {c['without_target']}")
    c = stats["images_crowd_included"]
    if (c["with_any_target"], c["without_target"]) != (EXPECTED_WITH_TARGET, EXPECTED_WITHOUT_TARGET):
        errors.append(f"effectifs {c['with_any_target']}/{c['without_target']} différents de "
                      f"{EXPECTED_WITH_TARGET}/{EXPECTED_WITHOUT_TARGET}")

    # 5. Manifeste et statistiques
    stats["sha256"] = {ANN_ZIP_NAME: zip_sha, "instances_val2017.json": json_sha}
    if not args.verify_only:
        manifest = {
            "source_annotations": ANN_URL,
            "source_images": IMG_URL.replace("{:012d}", "{id:012d}"),
            "sha256_annotations_zip": zip_sha,
            "sha256_instances_val2017_json": json_sha,
            "images": [{"id": i, "file_name": IMG_NAME.format(i), "sha256": entries[i]} for i in ids if i in entries],
        }
        manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    elif old_manifest:
        if set(old_manifest) != set(entries):
            errors.append("liste d'images différente de celle du manifeste")
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (m["sha256_annotations_zip"], m["sha256_instances_val2017_json"]) != (zip_sha, json_sha):
            errors.append("SHA-256 des annotations différent du manifeste")
    else:
        errors.append(f"manifeste absent : {manifest_path}")
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"Durée : {time.perf_counter() - t0:.1f} s")
    if errors:
        print(f"{len(errors)} erreur(s) :", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print("Toutes les vérifications sont passées.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
