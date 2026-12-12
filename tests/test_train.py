"""Tests for the training protocol: folds, fold capping, objectives, round-trip."""
import numpy as np
import pytest
import torch

from berrnamap.train import (
    EDIT_THRESHOLD, SEED, TRAIN_CAP, cap_training_fold, fit_oof, focal_bce,
    infer_oof, make_folds, make_target,
)


def toy_universe(n=600, n_genes=40, seed=0):
    rng = np.random.default_rng(seed)
    genes = rng.integers(0, n_genes, n)
    rate = rng.random(n) * 0.05
    edited = (rate > EDIT_THRESHOLD).astype(np.int64)
    return genes, rate.astype(np.float32), edited


# ---------------------------------------------------------------- fold protocol
def test_folds_are_grouped_by_gene():
    """No gene may appear in two folds; that is what makes the OOF held-out."""
    genes, _, edited = toy_universe()
    for _, test_idx in make_folds(edited, genes):
        train_genes = set(genes) - set(genes[test_idx])
        assert not (set(genes[test_idx]) & train_genes)


def test_folds_cover_every_position_exactly_once():
    genes, _, edited = toy_universe()
    seen = np.concatenate([test for _, test in make_folds(edited, genes)])
    assert sorted(seen) == list(range(len(genes)))


def test_folds_are_reproducible_for_a_fixed_seed():
    genes, _, edited = toy_universe()
    first = [t.tolist() for _, t in make_folds(edited, genes, SEED)]
    second = [t.tolist() for _, t in make_folds(edited, genes, SEED)]
    assert first == second


# ---------------------------------------------------------------- fold capping
def test_cap_is_a_no_op_below_the_budget():
    edited = np.array([0, 1, 0, 1])
    idx = np.arange(4)
    assert np.array_equal(cap_training_fold(idx, edited, np.random.default_rng(0), cap=10), idx)


def test_cap_keeps_every_edited_position():
    rng = np.random.default_rng(0)
    edited = np.zeros(1000, np.int64)
    edited[:50] = 1
    capped = cap_training_fold(np.arange(1000), edited, rng, cap=200)
    assert set(np.flatnonzero(edited)).issubset(set(capped.tolist()))


def test_cap_respects_the_budget():
    rng = np.random.default_rng(0)
    edited = np.zeros(5000, np.int64)
    edited[:100] = 1
    assert len(cap_training_fold(np.arange(5000), edited, rng, cap=500)) <= 500


def test_cap_holds_at_least_one_to_one_balance_when_positives_are_abundant():
    """With more positives than half the budget, negatives must still match them."""
    rng = np.random.default_rng(0)
    edited = np.zeros(5000, np.int64)
    edited[:400] = 1
    capped = cap_training_fold(np.arange(5000), edited, rng, cap=500)
    n_pos = int(edited[capped].sum())
    n_neg = len(capped) - n_pos
    assert n_neg >= n_pos * 0.9, f"{n_neg} negatives against {n_pos} positives"


def test_published_cap_default_is_400k():
    assert TRAIN_CAP == 400_000


# ---------------------------------------------------------------- objectives
def test_focal_loss_is_lower_for_confident_correct_predictions():
    y = torch.tensor([1.0, 0.0])
    confident = focal_bce(torch.tensor([6.0, -6.0]), y)
    wrong = focal_bce(torch.tensor([-6.0, 6.0]), y)
    assert confident < wrong


def test_focal_down_weights_easy_examples_relative_to_plain_bce():
    """The gamma term is what distinguishes focal loss; gamma=0 removes it."""
    logits, y = torch.tensor([4.0]), torch.tensor([1.0])
    assert focal_bce(logits, y, gamma=2.0) < focal_bce(logits, y, gamma=0.0)


def test_logmse_target_is_log1p_of_percent_rate():
    rate = np.array([0.0, 0.01, 1.0], np.float32)
    target = make_target("logmse", rate, None, np.arange(3), "cpu").numpy()
    assert np.allclose(target, np.log1p(100 * rate), atol=1e-6)


def test_logmse_target_clips_rates_above_one():
    rate = np.array([5.0], np.float32)
    target = make_target("logmse", rate, None, np.arange(1), "cpu").numpy()
    assert np.allclose(target, np.log1p(100.0), atol=1e-6)


def test_focal_target_is_the_binary_edited_flag():
    edited = np.array([0, 1, 1], np.int64)
    target = make_target("focal", None, edited, np.arange(3), "cpu").numpy()
    assert np.array_equal(target, np.array([0.0, 1.0, 1.0], np.float32))


# ---------------------------------------------------------------- end to end
def motif_inputs(hand):
    def get_inputs(index, device):
        return (torch.from_numpy(hand[index]).to(device),)
    return get_inputs


def test_fit_oof_scores_every_position():
    genes, rate, _ = toy_universe(n=300, n_genes=20)
    hand = np.random.default_rng(1).random((300, 84)).astype(np.float32)
    oof = fit_oof("motif", motif_inputs(hand), rate, genes, epochs=1,
                  batch_size=64, device="cpu")
    assert oof.shape == (300,)
    assert not np.isnan(oof).any()


def test_fit_oof_is_reproducible():
    genes, rate, _ = toy_universe(n=300, n_genes=20)
    hand = np.random.default_rng(1).random((300, 84)).astype(np.float32)
    kwargs = dict(epochs=1, batch_size=64, device="cpu")
    first = fit_oof("motif", motif_inputs(hand), rate, genes, **kwargs)
    second = fit_oof("motif", motif_inputs(hand), rate, genes, **kwargs)
    assert np.allclose(first, second)


def test_checkpoint_round_trip_reproduces_the_oof(tmp_path):
    """Saved parameters must regenerate the OOF exactly, with no training."""
    genes, rate, _ = toy_universe(n=300, n_genes=20)
    hand = np.random.default_rng(1).random((300, 84)).astype(np.float32)
    trained = fit_oof("motif", motif_inputs(hand), rate, genes, epochs=1,
                      batch_size=64, device="cpu", ckpt_dir=str(tmp_path))
    reloaded = infer_oof("motif", motif_inputs(hand), rate, genes, str(tmp_path),
                         device="cpu")
    assert np.allclose(trained, reloaded, atol=1e-6)


def test_focal_run_completes():
    """ADAR constructs train under focal loss on the clipped delta."""
    genes, rate, edited = toy_universe(n=300, n_genes=20)
    hand = np.random.default_rng(2).random((300, 84)).astype(np.float32)
    oof = fit_oof("motif", motif_inputs(hand), rate, genes, loss="focal",
                  edited=edited, epochs=1, batch_size=64, device="cpu")
    assert not np.isnan(oof).any()


def test_unknown_loss_is_rejected():
    genes, rate, _ = toy_universe(n=50, n_genes=5)
    hand = np.zeros((50, 84), np.float32)
    with pytest.raises(ValueError, match="unknown loss"):
        fit_oof("motif", motif_inputs(hand), rate, genes, loss="huber")


def test_mismatched_input_lengths_are_rejected():
    genes, rate, _ = toy_universe(n=50, n_genes=5)
    hand = np.zeros((50, 84), np.float32)
    with pytest.raises(ValueError, match="same length"):
        fit_oof("motif", motif_inputs(hand), rate, genes[:10])
