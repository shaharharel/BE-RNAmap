"""Editing index and panel enrichment.

The editing index is the coverage-weighted editing rate over a set of positions,

    index = 100 * sum(edited reads) / sum(coverage)

computed from observed reads only. The model never contributes to the index; it
only decides which positions enter the panel. That separation is what makes the
enrichment interpretable: a panel's enrichment is its observed index divided by
the index of the whole scored universe, so a value of 1 means the panel is no
better than picking positions at random.

Two controls accompany every panel. Ranking by coverage instead of by model
score shows how much of the enrichment is explained by read depth alone, and
random selection gives the 1.0 floor. Confidence intervals come from a
gene-block bootstrap, which resamples whole genes because positions within a
gene share coverage and sequence context and are not independent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_K_PERCENT = (0.1, 0.5, 1.0, 5.0, 10.0, 20.0)
N_BOOTSTRAP = 400
N_RANDOM = 100


def editing_index(edited, coverage) -> float:
    """Coverage-weighted editing index, as a percentage."""
    total_cov = np.sum(coverage)
    if total_cov <= 0:
        return float("nan")
    return 100.0 * np.sum(edited) / total_cov


def top_fraction_mask(score, fraction: float) -> np.ndarray:
    """Boolean mask of the top ``fraction`` of rows by descending score."""
    n = len(score)
    # Truncate, do not round. The published protocol takes int(fraction * n), so
    # rounding would select one extra position roughly half the time and shift
    # every reported enrichment. See tests/test_panel.py for the equivalence test.
    k = max(1, int(fraction * n))
    order = np.argsort(-np.asarray(score), kind="stable")[:k]
    mask = np.zeros(n, bool)
    mask[order] = True
    return mask


def _index_burden_at_k(order, edited, coverage, k_percent, total_edited):
    """Index and burden at each K%, walking one descending order with cumsums."""
    ed = np.cumsum(edited[order])
    cov = np.cumsum(coverage[order])
    out = {}
    for k_pct in k_percent:
        k = max(1, int(round((k_pct / 100.0) * len(order))))
        out[k_pct] = (100.0 * ed[k - 1] / cov[k - 1],
                      100.0 * ed[k - 1] / total_edited if total_edited > 0 else np.nan,
                      k)
    return out


def _gene_block_bootstrap(genes, score, edited, coverage, k_percent,
                          global_index, rng, n_boot=N_BOOTSTRAP):
    """Resample whole genes and recompute each panel's enrichment."""
    order = np.argsort(genes, kind="stable")
    sorted_genes = np.asarray(genes)[order]
    _, starts = np.unique(sorted_genes, return_index=True)
    blocks = np.split(order, starts[1:])
    draws = {k: [] for k in k_percent}
    n_genes = len(blocks)
    for _ in range(n_boot):
        picked = rng.integers(0, n_genes, n_genes)
        idx = np.concatenate([blocks[i] for i in picked])
        s, ed, cov = score[idx], edited[idx], coverage[idx]
        boot_global = editing_index(ed, cov)
        if not np.isfinite(boot_global) or boot_global <= 0:
            continue
        descending = np.argsort(-s, kind="stable")
        ed_c = np.cumsum(ed[descending])
        cov_c = np.cumsum(cov[descending])
        for k_pct in k_percent:
            k = max(1, int(round((k_pct / 100.0) * len(idx))))
            draws[k_pct].append((100.0 * ed_c[k - 1] / cov_c[k - 1]) / boot_global)
    return draws


def panel_enrichment(df, score_col="pred", *, k_percent=DEFAULT_K_PERCENT,
                     seed=0, n_boot=N_BOOTSTRAP, n_random=N_RANDOM):
    """Enrichment of model-selected panels against coverage and random controls.

    ``df`` needs the columns ``gene``, ``cov_t`` (coverage), ``ed_t`` (edited
    read count) and the score column. Returns one row per K% with the model,
    coverage and random indices, the model enrichment and its bootstrap
    interval, and the burden, the share of all observed edits the panel captures.
    """
    for col in ("gene", "cov_t", "ed_t", score_col):
        if col not in df.columns:
            raise KeyError(f"panel_enrichment needs a {col!r} column")

    n = len(df)
    coverage = df["cov_t"].to_numpy(float)
    edited = df["ed_t"].to_numpy(float)
    score = df[score_col].to_numpy(float)
    genes = df["gene"].to_numpy()
    rng = np.random.default_rng(seed)

    global_index = editing_index(edited, coverage)
    total_edited = edited.sum()

    model = _index_burden_at_k(np.argsort(-score, kind="stable"),
                               edited, coverage, k_percent, total_edited)
    cov_ctrl = _index_burden_at_k(np.argsort(-coverage, kind="stable"),
                                  edited, coverage, k_percent, total_edited)

    random_index = {k: [] for k in k_percent}
    for _ in range(n_random):
        shuffled = rng.permutation(n)
        ed_c = np.cumsum(edited[shuffled])
        cov_c = np.cumsum(coverage[shuffled])
        for k_pct in k_percent:
            k = max(1, int(round((k_pct / 100.0) * n)))
            random_index[k_pct].append(100.0 * ed_c[k - 1] / cov_c[k - 1])

    boot = _gene_block_bootstrap(genes, score, edited, coverage, k_percent,
                                 global_index, rng, n_boot)

    rows = []
    for k_pct in k_percent:
        m_index, m_burden, k = model[k_pct]
        c_index, c_burden, _ = cov_ctrl[k_pct]
        draws = boot[k_pct]
        lo, hi = (np.nanpercentile(draws, [2.5, 97.5]) if draws else (np.nan, np.nan))
        r_index = float(np.mean(random_index[k_pct]))
        rows.append({
            "k_percent": k_pct,
            "n_selected": int(k),
            "global_index": global_index,
            "model_index": m_index,
            "model_enrichment": m_index / global_index,
            "model_enrichment_lo": lo,
            "model_enrichment_hi": hi,
            "model_burden_percent": m_burden,
            "coverage_index": c_index,
            "coverage_enrichment": c_index / global_index,
            "random_index": r_index,
            "random_enrichment": r_index / global_index,
        })
    return pd.DataFrame(rows)


def gene_index(df, *, cov_col="cov_t", edited_col="ed_t"):
    """Per-gene editing index, the unit the hotspot deliverable is defined in."""
    grouped = df.groupby("gene", sort=True)
    out = grouped.apply(
        lambda g: pd.Series({
            "n_positions": len(g),
            "coverage": g[cov_col].sum(),
            "edited": g[edited_col].sum(),
            "index": editing_index(g[edited_col].to_numpy(), g[cov_col].to_numpy()),
        }),
        include_groups=False,
    )
    return out.reset_index()
