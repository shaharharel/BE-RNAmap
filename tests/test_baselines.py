"""Tests for the two model-free sequence baselines.

These exist to be beaten, so they have to be implemented honestly: fitted out of
fold on the same gene-grouped splits as the model, and never allowed to see a
test position's own rate. Several tests below check exactly that, because a
baseline that leaks is the easiest way to make a model look worse than it is,
and an over-weak baseline is the easiest way to make it look better.
"""
import numpy as np
import pytest

from berrnamap.baselines import (BASELINE_ARMS, KMER, MIN_POSITIVES_FOR_PWM,
                                 base_index, fit_oof, kmer_code)
from berrnamap.features import MOTIF_DIM, MOTIF_K

POSITIONS = 2 * MOTIF_K + 1


def one_hot(ids):
    """(n, 21) base ids -> (n, 84) one-hot, with 4 meaning unresolved."""
    n = len(ids)
    out = np.zeros((n, MOTIF_DIM), np.int8)
    for j in range(POSITIONS):
        col = ids[:, j]
        known = col < 4
        out[np.flatnonzero(known), j * 4 + col[known]] = 1
    return out


@pytest.fixture
def universe():
    """A universe whose editing depends only on the base just upstream."""
    rng = np.random.default_rng(0)
    n = 4000
    ids = rng.integers(0, 4, (n, POSITIONS))
    genes = np.array([f"G{i}" for i in rng.integers(0, 80, n)])
    # Base 3 (U) immediately upstream of centre raises the rate sharply.
    upstream_is_u = ids[:, MOTIF_K - 1] == 3
    rate = rng.beta(0.3, 40, n) + upstream_is_u * rng.beta(2, 30, n)
    return one_hot(ids), rate.astype(np.float64), genes, ids


def test_both_arms_are_named():
    assert BASELINE_ARMS == ("kmer", "pwm")


def test_base_index_maps_one_hot_back_to_bases():
    ids = np.array([[0, 1, 2, 3] * 5 + [2]], np.int64)
    assert np.array_equal(base_index(one_hot(ids)), ids)


def test_unresolved_positions_become_their_own_state():
    """An all-zero column is a base the window could not resolve, not an A."""
    ids = np.full((1, POSITIONS), 4, np.int64)
    oh = one_hot(ids)
    assert oh.sum() == 0
    assert np.all(base_index(oh) == 4)


def test_kmer_code_reads_the_central_pentanucleotide():
    ids = np.zeros((1, POSITIONS), np.int64)
    low = MOTIF_K - KMER // 2
    ids[0, low:low + KMER] = [1, 2, 3, 0, 1]
    expected = 0
    for base in [1, 2, 3, 0, 1]:
        expected = expected * 5 + base
    assert kmer_code(base_index(one_hot(ids)))[0] == expected


def test_kmer_code_ignores_bases_outside_the_pentanucleotide():
    rng = np.random.default_rng(1)
    ids = rng.integers(0, 4, (50, POSITIONS))
    low = MOTIF_K - KMER // 2
    before = kmer_code(base_index(one_hot(ids)))
    ids[:, :low] = 0                    # scramble the flanks only
    ids[:, low + KMER:] = 0
    after = kmer_code(base_index(one_hot(ids)))
    assert np.array_equal(before, after)


def test_both_baselines_return_one_score_per_position(universe):
    motif, rate, genes, _ = universe
    kmer, pwm = fit_oof(motif, rate, genes)
    assert kmer.shape == rate.shape
    assert pwm.shape == rate.shape
    assert np.isfinite(kmer).all()
    assert np.isfinite(pwm).all()


def test_baselines_find_a_signal_that_is_there(universe):
    """Both should rank the U-upstream positions above the rest."""
    motif, rate, genes, ids = universe
    kmer, pwm = fit_oof(motif, rate, genes)
    upstream_is_u = ids[:, MOTIF_K - 1] == 3
    for name, score in [("kmer", kmer), ("pwm", pwm)]:
        assert score[upstream_is_u].mean() > score[~upstream_is_u].mean(), name


def test_baselines_find_nothing_when_there_is_nothing(universe):
    """On shuffled labels the ranking must collapse to chance."""
    motif, rate, genes, ids = universe
    shuffled = np.random.default_rng(2).permutation(rate)
    kmer, pwm = fit_oof(motif, shuffled, genes)
    upstream_is_u = ids[:, MOTIF_K - 1] == 3
    for name, score in [("kmer", kmer), ("pwm", pwm)]:
        gap = abs(score[upstream_is_u].mean() - score[~upstream_is_u].mean())
        spread = score.std() + 1e-12
        assert gap / spread < 0.5, (name, gap, spread)


def test_scores_do_not_leak_the_position_s_own_rate(universe):
    """Changing one position's rate must not change its own k-mer score much.

    The k-mer table is a mean over a class, so a single position contributes
    only through its fold's table. If scoring were in-fold, spiking one rate
    would move that position's own score by roughly the spike.
    """
    motif, rate, genes, _ = universe
    base_scores, _ = fit_oof(motif, rate, genes)
    spiked = rate.copy()
    spiked[0] = 0.9
    new_scores, _ = fit_oof(motif, spiked, genes)
    assert abs(new_scores[0] - base_scores[0]) < 0.05


def test_every_position_is_scored_out_of_fold(universe):
    """No position may be left at its initial zero."""
    motif, rate, genes, _ = universe
    kmer, _ = fit_oof(motif, rate, genes)
    assert (kmer != 0).sum() == len(kmer)


def test_pwm_abstains_when_a_fold_has_too_few_positives():
    """Below the positive floor the log-odds are noise; the arm must abstain."""
    rng = np.random.default_rng(3)
    n = 1200
    ids = rng.integers(0, 4, (n, POSITIONS))
    genes = np.array([f"G{i}" for i in rng.integers(0, 40, n)])
    rate = np.full(n, 0.0001)
    rate[:5] = 0.5                      # far fewer positives than the floor
    kmer, pwm = fit_oof(one_hot(ids), rate, genes)
    assert MIN_POSITIVES_FOR_PWM == 100
    assert np.all(pwm == 0)
    assert not np.all(kmer == 0)        # the k-mer table still works


def test_unseen_pentanucleotide_falls_back_to_the_training_mean(universe):
    """A class absent from training must get the mean, never a NaN."""
    motif, rate, genes, ids = universe
    rare = ids.copy()
    rare[0, MOTIF_K - 2:MOTIF_K + 3] = 4        # an all-unresolved centre
    kmer, _ = fit_oof(one_hot(rare), rate, genes)
    assert np.isfinite(kmer).all()


def test_results_are_deterministic(universe):
    motif, rate, genes, _ = universe
    a_kmer, a_pwm = fit_oof(motif, rate, genes)
    b_kmer, b_pwm = fit_oof(motif, rate, genes)
    assert np.array_equal(a_kmer, b_kmer)
    assert np.array_equal(a_pwm, b_pwm)
