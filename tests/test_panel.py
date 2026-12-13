"""Tests for the editing index and panel enrichment."""
import numpy as np
import pandas as pd
import pytest

from berrnamap.panel import (
    editing_index, gene_index, panel_enrichment, top_fraction_mask,
)


# ---------------------------------------------------------------- editing index
def test_index_is_coverage_weighted_not_a_mean_of_rates():
    """A deep position must dominate a shallow one with the same rate."""
    deep_first = editing_index(np.array([10.0, 0.0]), np.array([1000.0, 10.0]))
    shallow_first = editing_index(np.array([0.0, 10.0]), np.array([1000.0, 10.0]))
    assert deep_first == pytest.approx(100 * 10 / 1010)
    assert shallow_first == pytest.approx(100 * 10 / 1010)
    assert editing_index(np.array([1.0]), np.array([100.0])) == pytest.approx(1.0)


def test_index_is_a_percentage():
    assert editing_index(np.array([50.0]), np.array([100.0])) == pytest.approx(50.0)


def test_index_of_zero_coverage_is_nan():
    assert np.isnan(editing_index(np.array([0.0]), np.array([0.0])))


# ---------------------------------------------------------------- top-fraction
def test_top_fraction_selects_the_highest_scores():
    mask = top_fraction_mask(np.array([1.0, 9.0, 5.0, 2.0]), 0.5)
    assert mask.tolist() == [False, True, True, False]


def test_top_fraction_always_selects_at_least_one():
    assert top_fraction_mask(np.arange(1000.0), 0.0).sum() == 1


# ---------------------------------------------------------------- enrichment
def make_universe(n=4000, n_genes=100, signal=True, seed=0):
    rng = np.random.default_rng(seed)
    gene = rng.integers(0, n_genes, n)
    cov = rng.integers(10, 200, n).astype(float)
    latent = rng.random(n)
    rate = latent * 0.08 if signal else rng.random(n) * 0.08
    edited = np.round(cov * rate)
    pred = latent if signal else rng.random(n)
    return pd.DataFrame({"gene": gene, "cov_t": cov, "ed_t": edited, "pred": pred})


def test_a_predictive_score_enriches_above_one():
    out = panel_enrichment(make_universe(signal=True), n_boot=40, n_random=10)
    top = out[out.k_percent == 1.0].iloc[0]
    assert top.model_enrichment > 1.5


def test_an_uninformative_score_sits_near_one():
    out = panel_enrichment(make_universe(signal=False), n_boot=40, n_random=10)
    top = out[out.k_percent == 5.0].iloc[0]
    assert 0.6 < top.model_enrichment < 1.6


def test_random_control_is_about_one_at_every_k():
    out = panel_enrichment(make_universe(), n_boot=20, n_random=40)
    assert np.allclose(out.random_enrichment, 1.0, atol=0.25)


def test_burden_rises_with_panel_size():
    out = panel_enrichment(make_universe(), n_boot=20, n_random=10)
    burden = out.sort_values("k_percent").model_burden_percent.to_numpy()
    assert np.all(np.diff(burden) >= -1e-9)


def test_burden_never_exceeds_one_hundred_percent():
    out = panel_enrichment(make_universe(), n_boot=20, n_random=10)
    assert out.model_burden_percent.max() <= 100.0 + 1e-9


def test_bootstrap_interval_brackets_the_point_estimate():
    out = panel_enrichment(make_universe(signal=True), n_boot=120, n_random=10)
    row = out[out.k_percent == 5.0].iloc[0]
    assert row.model_enrichment_lo <= row.model_enrichment <= row.model_enrichment_hi


def test_enrichment_is_reproducible_for_a_fixed_seed():
    df = make_universe()
    a = panel_enrichment(df, seed=7, n_boot=30, n_random=10)
    b = panel_enrichment(df, seed=7, n_boot=30, n_random=10)
    pd.testing.assert_frame_equal(a, b)


def test_missing_columns_are_reported_clearly():
    with pytest.raises(KeyError, match="cov_t"):
        panel_enrichment(pd.DataFrame({"gene": [1], "ed_t": [1], "pred": [1.0]}))


def test_model_and_coverage_controls_are_computed_on_the_same_universe():
    """Both rankings must select the same number of positions at each K."""
    out = panel_enrichment(make_universe(), n_boot=20, n_random=10)
    assert (out.n_selected > 0).all()
    assert out.global_index.nunique() == 1


# ---------------------------------------------------------------- gene index
def test_gene_index_aggregates_within_gene():
    df = pd.DataFrame({"gene": ["A", "A", "B"],
                       "cov_t": [100.0, 100.0, 50.0],
                       "ed_t": [1.0, 3.0, 5.0]})
    out = gene_index(df).set_index("gene")
    assert out.loc["A", "index"] == pytest.approx(100 * 4 / 200)
    assert out.loc["B", "index"] == pytest.approx(100 * 5 / 50)
    assert out.loc["A", "n_positions"] == 2


def test_panel_size_truncates_exactly_as_the_published_protocol_does():
    """Regression guard for the selection rule.

    The published code takes int(fraction * n). Rounding instead selects one
    extra position whenever the product's fractional part is at least a half,
    which happens for about half of all universe sizes and shifts every
    enrichment that gets reported. This test pins the rule itself.
    """
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(50, 20000))
        score = rng.random(n)
        for fraction in (0.001, 0.005, 0.01, 0.05, 0.10, 0.20):
            expected = max(1, int(fraction * n))
            assert top_fraction_mask(score, fraction).sum() == expected


def test_enrichment_matches_the_published_formula_exactly():
    """End-to-end equivalence with the research implementation of `enrich`."""
    def published(pred, rate, cov, fraction):
        edited = rate * cov
        global_index = 100 * edited.sum() / max(cov.sum(), 1e-9)
        order = np.argsort(-pred)
        top = order[:max(1, int(fraction * len(pred)))]
        index = 100 * edited[top].sum() / max(cov[top].sum(), 1e-9)
        return index / max(global_index, 1e-9)

    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(100):
        n = int(rng.integers(500, 20000))
        pred = rng.random(n)
        rate = rng.beta(0.3, 20, n)
        cov = rng.integers(1, 500, n).astype(float)
        edited = rate * cov
        total = editing_index(edited, cov)
        for fraction in (0.001, 0.005, 0.01, 0.05, 0.10, 0.20):
            mask = top_fraction_mask(pred, fraction)
            mine = editing_index(edited[mask], cov[mask]) / total
            worst = max(worst, abs(published(pred, rate, cov, fraction) - mine))
    assert worst < 1e-12, worst
