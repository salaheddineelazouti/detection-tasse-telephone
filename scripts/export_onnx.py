"""Export des modèles D-FINE (Hugging Face) vers ONNX et vérification de l'export.

Pour chaque modèle demandé :
1. téléchargement de la révision figée (hash de commit) du dépôt Hugging Face ;
2. lecture de la correspondance des classes (config.id2label, copiée dans le registre) et du
   prétraitement (preprocessor_config.json), avec vérification des noms « cup » et « cell phone » ;
3. export ONNX (torch.onnx.export, opset 17, entrée fixe 1 x 3 x 640 x 640) vers models/<nom>.onnx ;
4. mise à jour du registre models/models.json (révision, classes, prétraitement, SHA-256) ;
5. vérification sur des images COCO de la sélection (si data/coco est présent) :
   prétraitement NumPy/Pillow du service contre le processeur Hugging Face,
   ONNX Runtime contre PyTorch, post-traitement NumPy contre post_process_object_detection.
   Résultat écrit dans models/export_check_<nom>.json.

Utilisation :
    python scripts/export_onnx.py                  # les deux modèles
    python scripts/export_onnx.py --models dfine_small --check-images 50

Dépendances : requirements-export.txt (PyTorch, transformers, onnx).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import transformers
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import DEFAULT_MODELS_DIR, REGISTRY_FILE, TARGET_LABELS, ModelSpec  # noqa: E402
from app.detector import postprocess, preprocess, sha256_file  # noqa: E402
from evaluation.data import image_path, read_selection  # noqa: E402

# Révisions figées des dépôts Hugging Face (hash de commit)
CATALOG = {
    "dfine_small": {"hf_repo": "ustc-community/dfine-small-coco", "revision": "f79e65b5fbb33ceb9d3ebba042955d7410c608f8"},
    "dfine_nano": {"hf_repo": "ustc-community/dfine-nano-coco", "revision": "066438d3d8f0da137a37b38fdf3368fd4afceced"},
}
OPSET = 17
DEFAULT_SCORE_THRESHOLD = 0.5  # valeur initiale ; evaluation.run --update-registry écrit le seuil choisi sur le split dev
RESAMPLE_NAMES = {2: "bilinear", 3: "bicubic"}
CHECK_THRESHOLD = 0.3


class OnnxWrapper(torch.nn.Module):
    """Expose (logits, pred_boxes) en sortie, au lieu de l'objet de sortie Hugging Face."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor):
        out = self.model(pixel_values=pixel_values)
        return out.logits, out.pred_boxes


def preprocessing_from_processor(proc) -> dict:
    """Paramètres de prétraitement du processeur Hugging Face, limités au cas reproduit par le service."""
    if getattr(proc, "do_normalize", False) or getattr(proc, "do_pad", False) or not proc.do_resize:
        raise ValueError("prétraitement non pris en charge : normalisation, remplissage ou absence de redimensionnement")
    size = dict(proc.size) if not isinstance(proc.size, dict) else proc.size
    size = {k: v for k, v in size.items() if v is not None}
    if set(size) != {"height", "width"}:
        raise ValueError(f"taille d'entrée non prise en charge : {size}")
    return {
        "input_size": {"height": int(size["height"]), "width": int(size["width"])},
        "preprocessing": {
            "resample": RESAMPLE_NAMES[int(proc.resample)],
            "rescale_factor": float(proc.rescale_factor),
            "normalize": False,
            "keep_aspect_ratio": False,
        },
    }


def model_card_license(repo: str, revision: str, previous: str | None) -> str | None:
    """Licence déclarée dans l'en-tête de la fiche du modèle ; valeur précédente du registre si l'API échoue."""
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(repo, revision=revision).card_data.get("license")
    except Exception as exc:  # noqa: BLE001
        print(f"licence non lue sur Hugging Face ({exc}) : valeur conservée {previous!r}", file=sys.stderr)
        return previous


def verify(name: str, entry: dict, model, proc, onnx_path: Path, n_images: int, num_threads: int) -> dict:
    """Compare prétraitement, inférence et post-traitement du service à la chaîne Hugging Face."""
    spec = ModelSpec.from_dict(name, entry)
    options = ort.SessionOptions()
    options.intra_op_num_threads = num_threads
    session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
    ids = [i for i in read_selection()[:n_images] if image_path(i).exists()]
    report = {
        "images": len(ids),
        "threshold": CHECK_THRESHOLD,
        "pixel_max_abs_diff": 0.0,
        "pixel_mean_abs_diff": 0.0,
        "pixels_differing_fraction": 0.0,
        "images_with_different_detections_ort_vs_torch": 0,
        "images_with_different_detections_service_vs_hf": 0,
        "max_box_diff_px_ort_vs_torch": 0.0,
        "max_score_diff_ort_vs_torch": 0.0,
        "max_box_diff_px_service_vs_hf": 0.0,
        "max_score_diff_service_vs_hf": 0.0,
        "images_with_different_detections_postprocess_numpy_vs_hf": 0,
        "max_box_diff_px_postprocess_numpy_vs_hf": 0.0,
        "max_score_diff_postprocess_numpy_vs_hf": 0.0,
    }
    if not ids:
        report["note"] = "data/coco absent : aucune vérification sur images"
        return report

    names = model.config.id2label

    def hf_post(logits, boxes, w, h):
        out = types.SimpleNamespace(logits=torch.as_tensor(logits), pred_boxes=torch.as_tensor(boxes))
        r = proc.post_process_object_detection(out, threshold=CHECK_THRESHOLD, target_sizes=[(h, w)])[0]
        dets = [(names[int(l)], float(s), b.numpy().astype(np.float64)) for l, s, b in zip(r["labels"], r["scores"], r["boxes"])]
        dets = [d for d in dets if d[0] in TARGET_LABELS]
        return sorted(dets, key=lambda d: -d[1])

    def as_tuples(dets):
        return [(d.label, d.score, np.array(d.box)) for d in dets]

    def compare(a, b, key):
        if len(a) != len(b) or any(x[0] != y[0] for x, y in zip(a, b)):
            report[f"images_with_different_detections_{key}"] += 1
            return
        for x, y in zip(a, b):
            report[f"max_box_diff_px_{key}"] = max(report[f"max_box_diff_px_{key}"], float(np.abs(x[2] - y[2]).max()))
            report[f"max_score_diff_{key}"] = max(report[f"max_score_diff_{key}"], abs(x[1] - y[1]))

    mean_diffs, frac = [], []
    for i in ids:
        image = Image.open(image_path(i)).convert("RGB")
        w, h = image.size
        hf_pixels = proc(images=image, return_tensors="pt")["pixel_values"]
        ours = preprocess(image, spec.input_height, spec.input_width, spec.rescale_factor, spec.resample)
        diff = np.abs(hf_pixels.numpy() - ours)
        report["pixel_max_abs_diff"] = max(report["pixel_max_abs_diff"], float(diff.max()))
        mean_diffs.append(float(diff.mean()))
        frac.append(float((diff > 1e-6).mean()))

        with torch.inference_mode():
            t_logits, t_boxes = (t.numpy() for t in OnnxWrapper(model).eval()(hf_pixels))
        o_logits, o_boxes = session.run(None, {"pixel_values": hf_pixels.numpy()})
        s_logits, s_boxes = session.run(None, {"pixel_values": ours})

        torch_dets = hf_post(t_logits, t_boxes, w, h)
        compare(hf_post(o_logits, o_boxes, w, h), torch_dets, "ort_vs_torch")
        service = as_tuples(postprocess(s_logits, s_boxes, w, h, spec.label_ids, CHECK_THRESHOLD))
        compare(service, torch_dets, "service_vs_hf")
        numpy_post = as_tuples(postprocess(o_logits, o_boxes, w, h, spec.label_ids, CHECK_THRESHOLD))
        # comparaison sans rognage : le service rogne les boîtes aux bords de l'image, pas Hugging Face
        hf_clipped = [(lab, s, np.clip(b, 0, [w, h, w, h])) for lab, s, b in hf_post(o_logits, o_boxes, w, h)]
        compare(numpy_post, hf_clipped, "postprocess_numpy_vs_hf")

    report["pixel_mean_abs_diff"] = float(np.mean(mean_diffs))
    report["pixels_differing_fraction"] = float(np.mean(frac))
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in report.items()}


def export_one(name: str, models_dir: Path, n_images: int, num_threads: int) -> dict:
    repo, revision = CATALOG[name]["hf_repo"], CATALOG[name]["revision"]
    print(f"[{name}] {repo}@{revision}", flush=True)
    model = AutoModelForObjectDetection.from_pretrained(repo, revision=revision).eval()
    proc = AutoImageProcessor.from_pretrained(repo, revision=revision)

    registry_path = models_dir / REGISTRY_FILE
    registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.exists() else {"models": {}}
    previous = registry["models"].get(name, {})
    entry = {
        "hf_repo": repo,
        "revision": revision,
        "license": model_card_license(repo, revision, previous.get("license")),
        "onnx_file": f"{name}.onnx",
        "num_queries": int(model.config.num_queries),
        "id2label": {str(k): v for k, v in sorted(model.config.id2label.items())},
        **preprocessing_from_processor(proc),
        "score_threshold": previous.get("score_threshold", DEFAULT_SCORE_THRESHOLD),
    }
    if "score_threshold_source" in previous:
        entry["score_threshold_source"] = previous["score_threshold_source"]
    spec = ModelSpec.from_dict(name, entry)  # vérifie que chaque classe cible apparaît une fois dans id2label
    print(f"[{name}] classes cibles : {spec.label_ids}, prétraitement : {entry['preprocessing']}", flush=True)

    height, width = entry["input_size"]["height"], entry["input_size"]["width"]
    sample_path = image_path(read_selection()[0])
    if sample_path.exists():
        example = proc(images=Image.open(sample_path).convert("RGB"), return_tensors="pt")["pixel_values"]
    else:
        example = torch.rand(1, 3, height, width)
    onnx_path = models_dir / entry["onnx_file"]
    # torch.onnx.export remet le module exporté dans son mode d'origine. Une enveloppe neuve est en
    # mode entraînement : sans .eval(), l'export repasserait aussi le modèle D-FINE en mode entraînement.
    wrapper = OnnxWrapper(model).eval()
    t0 = time.perf_counter()
    torch.onnx.export(
        wrapper,
        (example,),
        str(onnx_path),
        input_names=["pixel_values"],
        output_names=["logits", "pred_boxes"],
        opset_version=OPSET,
        dynamo=False,
    )
    if model.training:
        raise RuntimeError("le modèle PyTorch est repassé en mode entraînement après l'export")
    onnx.checker.check_model(str(onnx_path))
    print(f"[{name}] export en {time.perf_counter() - t0:.1f} s : {onnx_path} "
          f"({onnx_path.stat().st_size / 2**20:.1f} Mio)", flush=True)

    entry["onnx_sha256"] = sha256_file(onnx_path)
    entry["opset"] = OPSET
    entry["exported_with"] = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "onnx": onnx.__version__,
        "date": dt.date.today().isoformat(),
    }

    registry["models"][name] = entry
    registry_path.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    report = verify(name, entry, model, proc, onnx_path, n_images, num_threads)
    report.update(model=name, onnx_sha256=entry["onnx_sha256"])
    (models_dir / f"export_check_{name}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Export ONNX des modèles D-FINE et vérification contre Hugging Face.")
    parser.add_argument("--models", nargs="+", choices=list(CATALOG), default=list(CATALOG),
                        help="modèles à exporter (défaut : tous)")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="dossier de sortie (défaut : models/)")
    parser.add_argument("--check-images", type=int, default=20,
                        help="nombre d'images COCO de la sélection pour la vérification (défaut : 20)")
    parser.add_argument("--threads", type=int, default=8, help="threads PyTorch et ONNX Runtime (défaut : 8)")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for name in args.models:
        report = export_one(name, args.models_dir, args.check_images, args.threads)
        # service_vs_hf n'est pas un critère d'échec : le service redimensionne avec Pillow,
        # Hugging Face avec torchvision, et un écart d'un niveau de gris peut faire passer un score
        # d'un côté du seuil. Les deux contrôles retenus comparent des entrées identiques.
        if report["images"] and (
            report["images_with_different_detections_ort_vs_torch"]
            or report["images_with_different_detections_postprocess_numpy_vs_hf"]
        ):
            failed.append(name)
    if failed:
        print(f"Écarts entre ONNX Runtime et PyTorch pour : {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
