"""Images annotées pour l'analyse d'erreurs : boîtes de référence et boîtes prédites.

Couleurs de la palette Okabe-Ito, lisible par les personnes daltoniennes :
référence appariée en vert bleuté, référence manquée (FN) en orange,
prédiction correcte (VP) en bleu, fausse détection (FP) en pourpre.
Trait plein pour les boîtes de référence, trait tireté pour les prédictions.
Les étiquettes des prédictions (classe et score) sont placées en premier ; une étiquette
qui chevaucherait une étiquette déjà placée n'est pas écrite, mais sa boîte reste tracée.
La légende est placée sous l'image pour ne masquer aucune boîte.
Les prédictions sont celles du cache results/raw/<config>.jsonl, au seuil indiqué
(par défaut, celui de results/metrics_<config>.json).

Utilisation :
    python -m evaluation.draw --config dfine_small --ids 1268 2149
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from app.config import TARGET_LABELS  # noqa: E402
from evaluation.data import FIGURES_DIR, RESULTS_DIR, image_path, load_annotations  # noqa: E402
from evaluation.inference import read_raw, to_predictions  # noqa: E402
from evaluation.metrics import match_image  # noqa: E402

# Palette Okabe-Ito : vert bleuté, orange, bleu, pourpre.
COLORS = {"gt": "#009E73", "fn": "#E69F00", "tp": "#0072B2", "fp": "#CC79A7"}
# Couleur du texte des étiquettes : noir sur fond clair, blanc sur fond foncé.
TEXT_COLORS = {"gt": "white", "fn": "black", "tp": "white", "fp": "black"}
STYLES = {"gt": "-", "fn": "-", "tp": "--", "fp": "--"}
LEGEND = {
    "gt": "référence appariée",
    "fn": "référence manquée (FN)",
    "tp": "prédiction correcte (VP)",
    "fp": "fausse détection (FP)",
}


def draw_image(image_id: int, config: str, threshold: float, images, preds, out_dir: Path = FIGURES_DIR) -> Path:
    ann = images[image_id]
    img = Image.open(image_path(image_id)).convert("RGB")
    fig, ax = plt.subplots(figsize=(10, 10 * img.height / img.width))
    ax.imshow(img)
    ax.set_axis_off()

    renderer = fig.canvas.get_renderer()
    placed = []  # emprises (en pixels) des étiquettes déjà écrites

    def rect(box, kind, text, text_below=False):
        x0, y0, x1, y1 = box
        ax.add_patch(mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=COLORS[kind],
                                        linewidth=2.5, linestyle=STYLES[kind]))
        y_text = y1 if text_below else y0
        t = ax.text(x0, y_text, text, color=TEXT_COLORS[kind], fontsize=9, va="top" if text_below else "bottom",
                    bbox={"facecolor": COLORS[kind], "alpha": 0.9, "pad": 1.5, "edgecolor": "none"})
        extent = t.get_window_extent(renderer)
        if any(extent.overlaps(other) for other in placed):
            t.remove()
        else:
            placed.append(extent)

    boxes = []
    for label in TARGET_LABELS:
        ps, r = match_image(ann, preds.get(image_id, []), label, threshold)
        boxes += [(p.box, "tp" if status == "tp" else "fp", f"{label} {p.score:.2f}", False)
                  for p, status in zip(ps, r.pred_status)]
        boxes += [(g.box, "gt" if matched else "fn", f"réf. {label}", True)
                  for g, matched in zip(ann.targets[label], r.gt_matched)]
    for box in sorted(boxes, key=lambda b: b[3]):  # prédictions d'abord
        rect(*box)

    handles = [mpatches.Patch(edgecolor=c, facecolor="none", linewidth=2.5, linestyle=STYLES[k], label=LEGEND[k])
               for k, c in COLORS.items()]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=9,
              frameon=False, handlelength=3)
    ax.set_title(f"COCO {image_id} | {config} | seuil {threshold:.2f}", fontsize=10)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{config}_{image_id}.png"
    fig.savefig(out, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return out


def chosen_threshold(config: str) -> float:
    metrics = json.loads((RESULTS_DIR / f"metrics_{config}.json").read_text(encoding="utf-8"))
    return metrics["threshold"]["chosen"]


def draw_many(config: str, ids: list[int], threshold: float | None = None, out_dir: Path = FIGURES_DIR) -> list[Path]:
    threshold = chosen_threshold(config) if threshold is None else threshold
    _, records = read_raw(RESULTS_DIR / "raw" / f"{config}.jsonl")
    preds = to_predictions(records)
    images, _ = load_annotations(ids)
    return [draw_image(i, config, threshold, images, preds, out_dir) for i in ids]


def main() -> int:
    parser = argparse.ArgumentParser(description="Images annotées (référence et prédictions) pour l'analyse d'erreurs.")
    parser.add_argument("--config", required=True, help="nom de la configuration (fichier results/raw/<config>.jsonl)")
    parser.add_argument("--ids", type=int, nargs="+", required=True, help="identifiants COCO des images")
    parser.add_argument("--threshold", type=float, default=None, help="seuil de score (défaut : seuil retenu)")
    parser.add_argument("--out-dir", type=Path, default=FIGURES_DIR, help="dossier de sortie (défaut : reports/figures)")
    args = parser.parse_args()
    for path in draw_many(args.config, args.ids, args.threshold, args.out_dir):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
