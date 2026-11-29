"""Commande unique d'évaluation : python -m evaluation.run

Étapes, dans l'ordre d'exécution. Pour chaque configuration de evaluation/configs.json :
1. inférence sur les 763 images avec la classe Detector du service et chronométrage de chaque
   image ; détections de score >= 0,05 mises en cache dans results/raw/<config>.jsonl ;
2. choix du seuil de score sur le split dev (maximum de la moyenne des F1 des deux classes) ;
3. précision, rappel et F1 par classe à IoU >= 0,5 au seuil choisi, sur le split test, le split
   dev et les 763 images ; rappel par taille d'objet ; fausses détections sur les images sans cible ;
4. intervalles de confiance à 95 % sur le split test, par bootstrap (tirages aléatoires répétés
   des images, avec remise) ;
5. contrôle croisé avec pycocotools : AP50 par classe, vrais et faux positifs au seuil choisi ;
6. liste des erreurs dans results/errors_<config>.csv ;
7. médiane et 95e centile des durées de l'étape 1, puis écriture de results/metrics_<config>.json.
Puis, pour l'ensemble des configurations :
8. différence de précision et de rappel entre la première configuration et chacune des autres,
   avec intervalle de confiance à 95 % par bootstrap apparié (mêmes tirages d'images pour les deux),
   écrite dans results/paired_bootstrap.json ;
9. tableau results/comparison.md ;
10. images annotées des erreurs listées dans evaluation/figures.json, dans reports/figures/.
Option --update-registry : écrit les seuils choisis à l'étape 2 dans models/models.json, d'où le
service lit son seuil par défaut.

L'évaluation lit toujours les modèles dans models/ à la racine du dépôt et choisit elle-même le
seuil : les variables MODELS_DIR, MODEL_PATH, SCORE_THRESHOLD et NUM_THREADS du service sont ignorées.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import sys

import numpy as np

from app.config import DEFAULT_MODELS_DIR, REGISTRY_FILE, TARGET_LABELS, Settings, load_model_spec
from app.detector import Detector, sha256_file
from evaluation import errors
from evaluation.coco_eval import CocoChecker
from evaluation.data import (
    CONFIG_FILE,
    FIGURES_DIR,
    FIGURES_FILE,
    RESULTS_DIR,
    ImageAnnotations,
    load_annotations,
    read_selection,
    read_split,
)
from evaluation.inference import RAW_MIN_SCORE, read_raw, run_inference, to_predictions, write_raw
from evaluation.machine import cpu_probe, machine_info
from evaluation.metrics import IOU_THRESHOLD, bootstrap, choose_threshold, evaluate, paired_bootstrap, per_image_counts

LATENCY_KEYS = ("total_ms", "inference_ms", "decode_ms", "preprocess_ms", "postprocess_ms")
BOOTSTRAP_SEED = 0


@dataclasses.dataclass
class EvalData:
    """Images de la sélection, splits, annotations et vérificateur pycocotools."""

    ids: list[int]
    dev: list[int]
    test: list[int]
    images: dict[int, ImageAnnotations]
    coco_ids: dict[str, int]
    checker: CocoChecker


def latency_stats(records: list[dict]) -> dict:
    out = {"images": len(records)}
    for key in LATENCY_KEYS:
        values = np.array([r["timings_ms"][key] for r in records])
        out[key] = {
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
            "mean": float(values.mean()),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return out


def get_records(config: dict, settings: Settings, ids: list[int], reuse: bool, warmup: int) -> tuple[dict, list[dict]]:
    """Étape 1 : inférence chronométrée, ou relecture du cache si --reuse-raw et si le fichier ONNX n'a pas changé."""
    spec = load_model_spec(config["model"], settings.models_dir)
    onnx_path = settings.models_dir / spec.onnx_file
    sha = sha256_file(onnx_path)
    raw_path = RESULTS_DIR / "raw" / f"{config['name']}.jsonl"
    if reuse and raw_path.exists():
        meta, records = read_raw(raw_path)
        if meta["onnx_sha256"] == sha and [r["image_id"] for r in records] == ids:
            print(f"[{config['name']}] cache réutilisé : {raw_path}", file=sys.stderr)
            return meta, records
        print(f"[{config['name']}] cache obsolète, nouvelle inférence", file=sys.stderr)
    detector = Detector(spec, onnx_path, config["num_threads"])
    print(f"[{config['name']}] inférence sur {len(ids)} images, {config['num_threads']} threads", file=sys.stderr)
    probe_before = cpu_probe()
    records = run_inference(detector, ids, settings, warmup=warmup)
    probe_after = cpu_probe()
    meta = {
        "config": config,
        "model": spec.name,
        "hf_repo": spec.hf_repo,
        "revision": spec.revision,
        "onnx_file": spec.onnx_file,
        "onnx_sha256": sha,
        "raw_min_score": RAW_MIN_SCORE,
        "warmup_images": warmup,
        "machine": machine_info(),
        "cpu_probe_before": probe_before,
        "cpu_probe_after": probe_after,
    }
    write_raw(raw_path, records, meta)
    return meta, records


def evaluate_config(config: dict, settings: Settings, data: EvalData, args: argparse.Namespace) -> tuple[dict, dict]:
    """Étapes 1 à 7 pour une configuration. Renvoie les métriques et les décomptes par image du split test."""
    meta, records = get_records(config, settings, data.ids, args.reuse_raw, args.warmup)
    preds = to_predictions(records)
    threshold = choose_threshold(data.images, preds, data.dev)
    t = threshold["chosen"]
    splits = {"test": data.test, "dev": data.dev, "all": data.ids}
    results = {name: evaluate(data.images, preds, split_ids, t) for name, split_ids in splits.items()}
    test_counts = per_image_counts(data.images, preds, data.test, t)
    ci = bootstrap(test_counts, n_resamples=args.bootstrap, seed=BOOTSTRAP_SEED)

    coco = {name: data.checker.ap50_and_counts(preds, splits[name], data.coco_ids, t) for name in ("test", "all")}
    check = {
        c: {k: {"ours": results["all"]["per_class"][c][k], "pycocotools": coco["all"][f"{k}_at_threshold"][c]} for k in ("tp", "fp")}
        for c in TARGET_LABELS
    }
    check_equal = all(v["ours"] == v["pycocotools"] for per_class in check.values() for v in per_class.values())
    if not check_equal:
        print(f"[{config['name']}] écart avec pycocotools : {check}", file=sys.stderr)

    split_of = {i: "dev" for i in data.dev} | {i: "test" for i in data.test}
    rows = errors.error_rows(data.images, preds, data.ids, split_of, t)
    errors.write_csv(RESULTS_DIR / f"errors_{config['name']}.csv", rows)

    metrics = {
        "config": config,
        "model": {k: meta[k] for k in ("model", "hf_repo", "revision", "onnx_file", "onnx_sha256")},
        "protocol": {
            "iou_threshold": IOU_THRESHOLD,
            "matching": "glouton par score décroissant, par image et par classe (règle COCOeval)",
            "raw_min_score": RAW_MIN_SCORE,
            "splits": {"dev": len(data.dev), "test": len(data.test), "all": len(data.ids)},
        },
        "threshold": threshold,
        "results": results,
        "bootstrap_test": ci,
        "pycocotools": {
            "ap50_test": coco["test"]["ap50"],
            "ap50_all": coco["all"]["ap50"],
            "counts_check_all": check,
            "counts_check_equal": check_equal,
        },
        "errors_summary": {"test": errors.summarize(rows, "test"), "all": errors.summarize(rows)},
        "latency": {
            **latency_stats(records),
            "warmup_images": meta["warmup_images"],
            "num_threads": config["num_threads"],
            "definition": {
                "total_ms": "decode_image + prétraitement + inférence + post-traitement (lecture du fichier exclue)",
                "inference_ms": "appel InferenceSession.run seul",
            },
            "machine": meta["machine"],
            "cpu_probe_before": meta["cpu_probe_before"],
            "cpu_probe_after": meta["cpu_probe_after"],
        },
    }
    return metrics, test_counts


def fmt(v: float | None, digits: int = 3) -> str:
    return "non défini" if v is None else f"{v:.{digits}f}".replace(".", ",")


def table(header: list[str]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]


def comparison_markdown(all_metrics: list[dict], paired: dict) -> str:
    first = all_metrics[0]
    n = first["protocol"]["splits"]
    pr_header = [f"{k} {c}" for c in TARGET_LABELS for k in ("Précision", "Rappel")]
    neg_header = ["Fausses détections (boîtes)", "Images sans cible avec fausse détection"]

    def pr_cells(m: dict, split: str) -> list[str]:
        r = m["results"][split]
        neg = r["negatives"]["all_classes"]
        return (
            [m["config"]["name"], fmt(m["threshold"]["chosen"], 2)]
            + [fmt(r["per_class"][c][k]) for c in TARGET_LABELS for k in ("precision", "recall")]
            + [str(neg["false_detections"]), f"{neg['images_with_false_detection']} sur {r['negatives']['images']}"]
        )

    def row(cells: list[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    lines = [
        "# Comparaison des configurations",
        "",
        f"Fichier produit par `python -m evaluation.run`. Seuil de score choisi sur le split dev ({n['dev']} images), "
        f"précision et rappel à IoU >= 0,5 mesurés sur le split test ({n['test']} images). "
        "Fausses détections : boîtes cup ou cell phone prédites sur les images sans aucune des deux classes. "
        "Latence : appel complet (décodage, prétraitement, inférence, post-traitement), mesurée sur les "
        f"{n['all']} images.",
        "",
        "## Split test",
        "",
        *table(["Configuration", "Seuil", *pr_header, *neg_header,
                f"Latence médiane, {n['all']} images (ms)", f"Latence au 95e centile, {n['all']} images (ms)"]),
    ]
    for m in all_metrics:
        lat = m["latency"]["total_ms"]
        lines.append(row(pr_cells(m, "test") + [fmt(lat["median"], 1), fmt(lat["p95"], 1)]))

    lines += [
        "",
        f"Intervalles de confiance à 95 % sur le split test (bootstrap : {first['bootstrap_test']['n_resamples']} "
        f"tirages des images avec remise, graine {first['bootstrap_test']['seed']}) :",
        "",
        *table(["Configuration", *pr_header]),
    ]
    for m in all_metrics:
        b = m["bootstrap_test"]["per_class"]
        lines.append(row([m["config"]["name"]] + [f"{fmt(b[c][k][0])} à {fmt(b[c][k][1])}" for c in TARGET_LABELS for k in ("precision", "recall")]))

    if paired["comparisons"]:
        lines += [
            "",
            "## Différence entre configurations (split test, bootstrap apparié)",
            "",
            f"Les deux configurations sont évaluées sur les mêmes images : chaque tirage ({paired['n_resamples']} tirages, "
            f"graine {paired['seed']}) reprend les mêmes images pour les deux, et l'intervalle porte sur la différence. "
            "Un intervalle qui ne contient pas 0 indique une différence au niveau de confiance de 95 %.",
            "",
            *table(["Comparaison", "Classe", "Mesure", "Différence", "Intervalle de confiance à 95 %"]),
        ]
        for comp in paired["comparisons"]:
            for c in TARGET_LABELS:
                for k, label in (("precision", "précision"), ("recall", "rappel")):
                    d = comp["per_class"][c][k]
                    lines.append(row([f"{comp['a']} moins {comp['b']}", c, label, fmt(d["difference"]),
                                      f"{fmt(d['interval'][0])} à {fmt(d['interval'][1])}"]))

    lines += ["", f"## Les {n['all']} images (dev et test, pour information)", "", *table(["Configuration", "Seuil", *pr_header, *neg_header])]
    lines += [row(pr_cells(m, "all")) for m in all_metrics]

    lines += [
        "",
        "## AP50 (pycocotools)",
        "",
        "AP50 : précision moyenne à IoU 0,5 sur toute la courbe précision-rappel, détections de score >= 0,05. "
        "Dernière colonne : nombres de vrais et de faux positifs au seuil choisi identiques entre "
        "evaluation/matching.py et pycocotools, sur les 763 images.",
        "",
        *table(["Configuration", *[f"AP50 {c} ({s})" for s in ("test", str(n["all"])) for c in TARGET_LABELS], "Décomptes identiques à pycocotools"]),
    ]
    for m in all_metrics:
        p = m["pycocotools"]
        lines.append(row([m["config"]["name"]] + [fmt(p[f"ap50_{s}"][c]) for s in ("test", "all") for c in TARGET_LABELS]
                         + ["oui" if p["counts_check_equal"] else "non"]))

    lat0 = first["latency"]
    lines += [
        "",
        "## Latence par image",
        "",
        f"Médiane et 95e centile sur les {n['all']} images, une mesure par image. Échauffement : avant la boucle, "
        f"les {lat0['warmup_images']} premières images de la sélection passent une fois sans chronométrage ; la boucle "
        f"chronomètre ensuite les {n['all']} images, y compris ces {lat0['warmup_images']}. Les configurations sont mesurées l'une après l'autre, dans un seul processus. "
        "Appel complet : décodage, prétraitement, inférence ONNX Runtime et post-traitement (lecture du fichier exclue). "
        "Inférence seule : InferenceSession.run. Produit matriciel : débit d'un produit de deux matrices 1024 x 1024 "
        "en float32 (NumPy), mesuré avant et après chaque configuration ; une baisse signale un ralentissement du processeur.",
        "",
        *table(["Configuration", "Threads", "Appel complet, médiane (ms)", "Appel complet, 95e centile (ms)",
                "Inférence seule, médiane (ms)", "Inférence seule, 95e centile (ms)", "Produit matriciel avant (GFLOP/s)",
                "Produit matriciel après (GFLOP/s)"]),
    ]
    for m in all_metrics:
        lat = m["latency"]
        lines.append(row([
            m["config"]["name"], str(lat["num_threads"]), fmt(lat["total_ms"]["median"], 1), fmt(lat["total_ms"]["p95"], 1),
            fmt(lat["inference_ms"]["median"], 1), fmt(lat["inference_ms"]["p95"], 1),
            fmt(lat["cpu_probe_before"]["matmul_gflops"], 0), fmt(lat["cpu_probe_after"]["matmul_gflops"], 0),
        ]))
    mach = lat0["machine"]
    lines += [
        "",
        f"Machine : {mach['cpu']}, {mach['physical_cores']} cœurs physiques, {mach['logical_processors']} processeurs logiques, "
        f"{fmt(mach['ram_gb'], 1)} Gio de mémoire, {mach['os']}, Python {mach['python']}, ONNX Runtime {mach['onnxruntime']}. "
        f"Mesure du {mach['timestamp']}.",
        "",
    ]
    return "\n".join(lines)


def update_registry(all_metrics: list[dict], models_dir) -> None:
    path = models_dir / REGISTRY_FILE
    registry = json.loads(path.read_text(encoding="utf-8"))
    for m in all_metrics:
        entry = registry["models"][m["config"]["model"]]
        entry["score_threshold"] = m["threshold"]["chosen"]
        entry["score_threshold_source"] = (
            f"evaluation.run : {m['threshold']['criterion']} ({dt.date.today().isoformat()})"
        )
    path.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"seuils écrits dans {path}", file=sys.stderr)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Évaluation des configurations sur les 763 images COCO val2017.")
    parser.add_argument("--configs", nargs="+", default=None, help="noms des configurations (défaut : toutes)")
    parser.add_argument("--reuse-raw", action="store_true",
                        help="réutilise results/raw/ si le fichier ONNX n'a pas changé (pas de nouvelle mesure de latence)")
    parser.add_argument("--warmup", type=int, default=10, help="images d'échauffement non chronométrées (défaut : 10)")
    parser.add_argument("--bootstrap", type=int, default=1000, help="nombre de tirages bootstrap (défaut : 1000)")
    parser.add_argument("--update-registry", action="store_true",
                        help="écrit le seuil choisi sur le split dev dans models/models.json")
    args = parser.parse_args()

    configs = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))["configs"]
    all_configs = args.configs is None
    if not all_configs:
        configs = [c for c in configs if c["name"] in args.configs]
    settings = dataclasses.replace(Settings.from_env(), models_dir=DEFAULT_MODELS_DIR, model_path=None, score_threshold=None)

    ids = read_selection()
    dev, test = read_split("dev"), read_split("test")
    if set(dev) & set(test) or sorted(dev + test) != sorted(ids):
        raise ValueError("les splits dev et test ne forment pas une partition de la sélection")
    images, coco_ids = load_annotations(ids)
    data = EvalData(ids, dev, test, images, coco_ids, CocoChecker())

    all_metrics, test_counts = [], []
    for config in configs:
        m, counts = evaluate_config(config, settings, data, args)
        (RESULTS_DIR / f"metrics_{config['name']}.json").write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        all_metrics.append(m)
        test_counts.append(counts)
        r = m["results"]["test"]["per_class"]
        print(f"[{config['name']}] seuil {m['threshold']['chosen']:.2f} | test : "
              + ", ".join(f"{c} P={r[c]['precision']:.3f} R={r[c]['recall']:.3f}" for c in TARGET_LABELS)
              + f" | latence médiane {m['latency']['total_ms']['median']:.1f} ms", file=sys.stderr)

        registry_threshold = load_model_spec(config["model"], settings.models_dir).score_threshold
        if registry_threshold != m["threshold"]["chosen"] and not args.update_registry:
            print(f"[{config['name']}] le registre indique le seuil {registry_threshold}, différent du seuil choisi "
                  f"{m['threshold']['chosen']} : relancer avec --update-registry", file=sys.stderr)

    if all_configs:
        paired = {"n_resamples": args.bootstrap, "seed": BOOTSTRAP_SEED, "level": 0.95, "split": "test", "comparisons": []}
        for m, counts in zip(all_metrics[1:], test_counts[1:]):
            diff = paired_bootstrap(test_counts[0], counts, n_resamples=args.bootstrap, seed=BOOTSTRAP_SEED)
            paired["comparisons"].append({"a": all_metrics[0]["config"]["name"], "b": m["config"]["name"], "per_class": diff["per_class"]})
        (RESULTS_DIR / "paired_bootstrap.json").write_text(json.dumps(paired, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (RESULTS_DIR / "comparison.md").write_text(comparison_markdown(all_metrics, paired), encoding="utf-8")

    figures = json.loads(FIGURES_FILE.read_text(encoding="utf-8")) if FIGURES_FILE.exists() else {}
    names = {m["config"]["name"] for m in all_metrics}
    for config_name, fig_ids in figures.items():
        if fig_ids and config_name in names:
            from evaluation.draw import draw_many  # matplotlib importé seulement ici

            for path in draw_many(config_name, fig_ids, out_dir=FIGURES_DIR):
                print(path, file=sys.stderr)

    if args.update_registry:
        update_registry(all_metrics, settings.models_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
