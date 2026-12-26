"""Small sanity tests for normalisation and the challenge metric.

Run from the repository root:  python -m pytest tests -q
"""
import os
import sys

import polars as pl

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from normalize import norm_addr, norm_name, skeleton  # noqa: E402
from evaluate import macro_f05  # noqa: E402


def test_legal_suffix_removed():
    core, sq, _, _ = norm_name("Sri Lakshmi Pharmacy Pvt. Ltd.")
    assert core == "sri lakshmi pharmacy"
    assert sq == "srilakshmipharmacy"


def test_domain_style_name():
    core, _, _, _ = norm_name("thconcord.com")
    assert core == "thconcord"


def test_skeleton_links_spelling_variants():
    assert skeleton("laxmi") == skeleton("lakshmi")


def test_address_numbers_are_cleaned():
    _, nums, _ = norm_addr("0684 45th Street")
    assert "684" in nums and "45" in nums


def test_missing_address_is_empty():
    assert norm_addr("null") == ("", [], [])


def _score(pred, gt, entities):
    p = pl.DataFrame(pred, schema={"si": pl.Int64, "oi": pl.Int64}, orient="row")
    g = pl.DataFrame(gt, schema={"si": pl.Int64, "oi": pl.Int64}, orient="row")
    return macro_f05(entities, p, g)


def test_metric_perfect_and_singletons():
    # entity 0 has one true match, entity 1 is a singleton
    assert _score([(0, 10)], [(0, 10)], [0, 1]) == 1.0


def test_metric_wrong_match_on_singleton_scores_zero():
    # predicting any match for a singleton scores 0 for that entity
    assert _score([(1, 99)], [], [1]) == 0.0


def test_metric_is_precision_heavy():
    # one true match, two predicted (one correct): precision 0.5, recall 1 -> F0.5 = 0.5556
    f = _score([(0, 10), (0, 11)], [(0, 10)], [0])
    assert abs(f - 1.25 * 0.5 * 1.0 / (0.25 * 0.5 + 1.0)) < 1e-9
