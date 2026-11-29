"""Découpage des 763 images en split dev (1/3, choix du seuil) et split test (2/3, mesures).

Tirage stratifié sur quatre groupes d'images : cup seule, cell phone seule, les deux,
aucune des deux. Graine fixe : le même découpage est reproduit à chaque exécution.
Les fichiers evaluation/splits/dev.txt et test.txt sont versionnés.

Utilisation :
    python -m evaluation.splits            # écrit les fichiers
    python -m evaluation.splits --check    # vérifie que les fichiers versionnés sont reproduits
"""

from __future__ import annotations

import argparse
import random
import sys

from evaluation.data import SPLIT_DIR, load_annotations, read_selection, read_split

SEED = 2026
DEV_FRACTION = 1 / 3
STRATA = ("cup_only", "cell_phone_only", "both", "neither")


def stratum(has_cup: bool, has_phone: bool) -> str:
    if has_cup and has_phone:
        return "both"
    if has_cup:
        return "cup_only"
    if has_phone:
        return "cell_phone_only"
    return "neither"


def make_split(strata: dict[int, str], seed: int = SEED) -> tuple[list[int], list[int]]:
    """Renvoie (dev, test), triés. strata : identifiant d'image -> groupe."""
    rng = random.Random(seed)
    dev, test = [], []
    for name in STRATA:
        ids = sorted(i for i, s in strata.items() if s == name)
        rng.shuffle(ids)
        n_dev = round(len(ids) * DEV_FRACTION)
        dev += ids[:n_dev]
        test += ids[n_dev:]
    return sorted(dev), sorted(test)


def compute_strata() -> dict[int, str]:
    ids = read_selection()
    images, _ = load_annotations(ids)
    return {i: stratum(images[i].has("cup"), images[i].has("cell phone")) for i in ids}


def main() -> int:
    parser = argparse.ArgumentParser(description="Split dev/test stratifié des 763 images.")
    parser.add_argument("--check", action="store_true", help="vérifie les fichiers existants sans les réécrire")
    args = parser.parse_args()
    strata = compute_strata()
    dev, test = make_split(strata)
    if args.check:
        same = read_split("dev") == dev and read_split("test") == test
        print("splits reproduits" if same else "splits différents des fichiers versionnés")
        return 0 if same else 1
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, ids in (("dev", dev), ("test", test)):
        (SPLIT_DIR / f"{name}.txt").write_text("\n".join(map(str, ids)) + "\n", encoding="utf-8")
    for name in STRATA:
        n_dev = sum(1 for i in dev if strata[i] == name)
        n_test = sum(1 for i in test if strata[i] == name)
        print(f"{name:16s} dev {n_dev:4d}  test {n_test:4d}")
    print(f"total            dev {len(dev):4d}  test {len(test):4d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
