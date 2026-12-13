"""The two model-free sequence baselines reported alongside BE-RNAmap.

Both read the same 84-column motif block the neural arms use, so they need no
genome access, and both are fitted out of fold on the same gene-grouped splits.
That is the point of them: they share the model's rows, folds and metric, so a
difference in score is a difference in method rather than in bookkeeping.

k-mer  Assigns each position the mean editing rate of its central pentanucleotide,
       estimated on the training folds. A pentanucleotide unseen in training
       falls back to the training mean. This is the crudest predictor that still
       knows sequence context, and for the APOBEC editors it is strong.

PWM    Scores the +/-10 window against per-position log-odds between edited and
       unedited training positions, with one pseudocount per cell. It can weigh
       positions independently but, unlike the k-mer table, cannot represent any
       interaction between them.

The one-hot block carries a fifth state per position: columns that are all zero
mark a base the window could not resolve. Both baselines keep that state rather
than forcing it to a nucleotide, so an unresolved base is its own category.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import MOTIF_K
from .train import EDIT_THRESHOLD, make_folds

KMER = 5                      # central pentanucleotide
N_BASE_STATES = 5             # A, C, G, U, and "unresolved"
MIN_POSITIVES_FOR_PWM = 100   # below this a fold's log-odds are too noisy to use


def base_index(motif):
    """(n, 84) one-hot -> (n, 21) base ids, with 4 where the one-hot is empty."""
    motif = np.asarray(motif)
    positions = 2 * MOTIF_K + 1
    panel = motif.reshape(len(motif), positions, 4)
    ids = panel.argmax(2).astype(np.int8)
    ids[panel.sum(2) == 0] = 4
    return ids


def kmer_code(ids):
    """Base-5 code of the central pentanucleotide, one integer per position."""
    low = MOTIF_K - KMER // 2
    central = ids[:, low:low + KMER].astype(np.int64)
    code = np.zeros(len(ids), np.int64)
    for j in range(KMER):
        code = code * N_BASE_STATES + central[:, j]
    return code


def _pwm_log_odds(ids, positives, negatives):
    """Per-position log-odds between edited and unedited training positions."""
    positions = 2 * MOTIF_K + 1
    lods = np.zeros((positions, N_BASE_STATES), np.float32)
    for j in range(positions):
        pos_counts = np.bincount(ids[positives, j], minlength=N_BASE_STATES) + 1.0
        neg_counts = np.bincount(ids[negatives, j], minlength=N_BASE_STATES) + 1.0
        lods[j] = np.log((pos_counts / pos_counts.sum()) / (neg_counts / neg_counts.sum()))
    return lods


def fit_oof(motif, rate, gene, threshold: float = EDIT_THRESHOLD):
    """Out-of-fold scores for both baselines on gene-grouped splits.

    Returns ``(kmer_score, pwm_score)``, each one score per input position.
    """
    ids = base_index(motif)
    code = kmer_code(ids)
    rate = np.asarray(rate, dtype=np.float64)
    edited = (rate > threshold).astype(np.int64)

    kmer_score = np.zeros(len(rate), np.float32)
    pwm_score = np.zeros(len(rate), np.float32)
    positions = 2 * MOTIF_K + 1

    for train_idx, test_idx in make_folds(edited, gene):
        table = pd.Series(rate[train_idx]).groupby(code[train_idx]).mean()
        kmer_score[test_idx] = (table.reindex(code[test_idx])
                                     .fillna(rate[train_idx].mean()).to_numpy())

        positives = train_idx[edited[train_idx] == 1]
        negatives = train_idx[edited[train_idx] == 0]
        if len(positives) < MIN_POSITIVES_FOR_PWM:
            continue
        lods = _pwm_log_odds(ids, positives, negatives)
        pwm_score[test_idx] = lods[np.arange(positions)[None, :], ids[test_idx]].sum(1)

    return kmer_score, pwm_score

# The two model-free arms, fitted by tabulation rather than gradient descent.
BASELINE_ARMS = ("kmer", "pwm")
