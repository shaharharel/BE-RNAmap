"""Tests for the gene-level aggregation and recovery statistics."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis.gene_hotspots import aggregate, auroc, recovery  # noqa: E402


# ---------------------------------------------------------------- auroc
def test_auroc_of_a_perfect_ranking_is_one():
    assert auroc([1, 2, 3, 4], [False, False, True, True]) == pytest.approx(1.0)


def test_auroc_of_an_inverted_ranking_is_zero():
    assert auroc([4, 3, 2, 1], [False, False, True, True]) == pytest.approx(0.0)


def test_auroc_of_a_constant_score_is_one_half():
    assert auroc([1, 1, 1, 1], [False, False, True, True]) == pytest.approx(0.5)


def test_auroc_is_nan_without_both_classes():
    assert np.isnan(auroc([1, 2, 3], [True, True, True]))
    assert np.isnan(auroc([1, 2, 3], [False, False, False]))


def test_auroc_handles_ties_by_average_rank():
    """Two tied scores straddling the boundary must not count as a perfect split."""
    assert 0.0 < auroc([1, 2, 2, 3], [False, False, True, True]) < 1.0


# ---------------------------------------------------------------- aggregation
def make_predictions():
    return pd.DataFrame({
        "gene": ["A", "A", "B", "B"],
        "cov_t": [100.0, 300.0, 50.0, 50.0],
        "ed_t": [1.0, 3.0, 5.0, 0.0],
        "pred": [0.0, 1.0, 0.5, 0.5],
    })


def test_aggregation_is_coverage_weighted_not_a_plain_mean():
    """Gene A's prediction must lean toward its deeply covered position."""
    genes = aggregate(make_predictions()).set_index("gene")
    assert genes.loc["A", "predicted_index"] == pytest.approx(0.75)


def test_observed_index_matches_the_coverage_weighted_definition():
    genes = aggregate(make_predictions()).set_index("gene")
    assert genes.loc["A", "observed_index"] == pytest.approx(100 * 4 / 400)
    assert genes.loc["B", "observed_index"] == pytest.approx(100 * 5 / 100)


def test_aggregation_counts_positions_and_coverage():
    genes = aggregate(make_predictions()).set_index("gene")
    assert genes.loc["A", "n_positions"] == 2
    assert genes.loc["A", "coverage"] == 400


def test_aggregation_returns_genes_ranked_by_prediction():
    genes = aggregate(make_predictions())
    assert genes.predicted_index.is_monotonic_decreasing


def test_every_gene_appears_exactly_once():
    genes = aggregate(make_predictions())
    assert genes.gene.tolist() == sorted(set(genes.gene))


# ---------------------------------------------------------------- recovery
def perfect_genes(n=50):
    """A gene table where prediction and observed index agree exactly."""
    rng = np.random.default_rng(0)
    observed = rng.random(n)
    return pd.DataFrame({
        "gene": [f"G{i}" for i in range(n)],
        "n_positions": 10,
        "coverage": rng.integers(100, 1000, n).astype(float),
        "predicted_index": observed,
        "observed_index": observed,
    })


def test_recovery_of_a_perfect_ranking_is_one():
    assert recovery(perfect_genes())["model_auroc"] == pytest.approx(1.0)


def test_recovery_reports_the_coverage_floor():
    stats = recovery(perfect_genes())
    assert "coverage_auroc" in stats
    assert 0.0 <= stats["coverage_auroc"] <= 1.0


def test_recovery_hotspot_count_follows_the_requested_fraction():
    stats = recovery(perfect_genes(100), top_fraction=0.2)
    assert stats["n_hotspots"] == 20
    assert stats["n_genes"] == 100


def test_recovery_keeps_at_least_one_hotspot():
    assert recovery(perfect_genes(10), top_fraction=0.001)["n_hotspots"] >= 1
