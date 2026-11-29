"""Splits dev/test versionnés : partition de la sélection et reproductibilité du tirage."""

from __future__ import annotations

import pytest

from evaluation.data import ANNOTATION_FILE, read_selection, read_split
from evaluation.splits import STRATA, make_split


def test_splits_partition_the_selection():
    ids, dev, test = read_selection(), read_split("dev"), read_split("test")
    assert len(ids) == 763
    assert not set(dev) & set(test)
    assert sorted(dev + test) == sorted(ids)
    assert len(dev) == 254 and len(test) == 509


def test_make_split_is_deterministic_and_stratified():
    strata = {i: STRATA[i % 4] for i in range(300)}
    dev_a, test_a = make_split(strata, seed=1)
    dev_b, test_b = make_split(strata, seed=1)
    assert (dev_a, test_a) == (dev_b, test_b)
    for name in STRATA:
        assert sum(strata[i] == name for i in dev_a) == 25


@pytest.mark.skipif(not ANNOTATION_FILE.exists(), reason="annotations COCO absentes (scripts/download_coco.py)")
def test_versioned_splits_are_reproduced():
    from evaluation.splits import compute_strata

    dev, test = make_split(compute_strata())
    assert dev == read_split("dev") and test == read_split("test")
