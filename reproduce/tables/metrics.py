#!/usr/bin/env python3
"""metrics.py -- the ONE canonical metric module for manuscript Tables 2-5.

The manuscript numbers were originally computed by several scripts with subtly different helpers
(ablate_mlp.enrich, pwm_kmer_baseline.burden/condsp, stop_table5_full.*). This module unifies them
so every table row uses byte-identical metric definitions. Definitions are copied verbatim from the
producing scripts and cross-checked against the manuscript (e.g. ABE panel @0.1%: idx 18.53 / ctrl
0.023 -> t/c 806x; 18.53/0.023 = 805.7 ~ 806).

Everything here is pure numpy/sklearn -- no torch, no GPU -- so it runs anywhere and is unit-testable.

Inputs are per-position arrays over an editor's covered-CDS universe (or the stop subset):
  pred   : model score used only to RANK (any monotone scale)
  rate_t : treated editing rate in [0,1]         (cov-weighted mismatch fraction)
  cov_t  : treated coverage
  rate_c : control (untreated) editing rate       [Table 2 control columns only]
  cov_c  : control coverage
  gene   : gene id per position                   [gene-block bootstrap only]
Label for AUROC/AUPRC/Sp+ is ybin = rate_t > 0.01 (the manuscript "edited" threshold).
"""
from __future__ import annotations
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, average_precision_score

KS = (0.001, 0.005, 0.01, 0.05, 0.10, 0.20)   # panel K% (0.1 .. 20)
EDIT_THR = 0.01                                 # rate_t > 1% == "edited"


def _topk(pred, k_frac):
    n = len(pred)
    return np.argsort(-pred)[:max(1, int(k_frac * n))]


def index(rate, cov, sel=None):
    """Levanon coverage-weighted editing index (percent) over sel (all positions if None)."""
    ed = rate * cov
    if sel is None:
        return 100.0 * ed.sum() / max(cov.sum(), 1e-9)
    return 100.0 * ed[sel].sum() / max(cov[sel].sum(), 1e-9)


def enrich_rows(pred, rate, cov):
    """Panel index + enrichment at every K. Matches ablate_mlp.enrich / oof_universe_gated.enrich."""
    G = index(rate, cov)
    rows = {}
    for k in KS:
        sel = _topk(pred, k)
        idx = index(rate, cov, sel)
        rows[round(k * 100, 3)] = {"idx": round(idx, 4), "enr": round(idx / max(G, 1e-9), 3),
                                    "n": int(len(sel))}
    return round(G, 4), rows


def burden_at(pred, rate, cov, k_frac=0.01):
    """Fraction of the TOTAL observed edited-read mass captured by the top-k panel. pwm_kmer.burden."""
    ed = rate * cov
    return float(ed[_topk(pred, k_frac)].sum() / max(ed.sum(), 1e-9))


def sp_plus(pred, rate):
    """Sp.+ = Spearman(pred, rate) restricted to edited positions (rate>1%). pwm_kmer.condsp."""
    m = rate > EDIT_THR
    if m.sum() < 5:
        return 0.0
    return float(np.corrcoef(rankdata(pred[m]), rankdata(rate[m]))[0, 1])


def auroc(pred, rate):
    y = (rate > EDIT_THR).astype(int)
    return float(roc_auc_score(y, pred)) if 0 < y.sum() < len(y) else float("nan")


def auprc(pred, rate):
    y = (rate > EDIT_THR).astype(int)
    return float(average_precision_score(y, pred)) if y.sum() > 0 else 0.0


def ablation_row(pred, rate, cov):
    """The 5 Table-4/Table-5 metrics for one modality arm, uniform definitions."""
    _, rows = enrich_rows(pred, rate, cov)
    return {
        "enr": round(rows[0.1]["enr"], 2),          # Enr.\ @0.1%
        "burden": round(burden_at(pred, rate, cov, 0.01) * 100, 1),   # Burden\ @1% (percent)
        "sp": round(sp_plus(pred, rate), 3),         # Sp.^+
        "auroc": round(auroc(pred, rate), 3),
        "auprc": round(auprc(pred, rate), 3),
    }


def panel_with_control(pred, rate_t, cov_t, rate_c, cov_c, n_universe=None):
    """Full Table-2 rows: treated idx/enr + control idx/enr + t/c fold, ranked by pred (treated OOF).

    Control uses the SAME pred ordering (the model never sees control) applied to the untreated
    rate/coverage. t/c fold = treated panel index / control panel index at the same positions.
    """
    G_t = index(rate_t, cov_t)
    G_c = index(rate_c, cov_c)
    N = n_universe or len(pred)
    out = {}
    for k in KS:
        sel = _topk(pred, k)
        it = index(rate_t, cov_t, sel)
        ic = index(rate_c, cov_c, sel)
        out[round(k * 100, 3)] = {
            "sites": int(round(k * N)),
            "idx": round(it, 4), "ctrl_idx": round(ic, 4),
            "enr": round(it / max(G_t, 1e-9), 3),
            "ctrl_enr": round(ic / max(G_c, 1e-9), 3),
            "tc": round(it / max(ic, 1e-12), 1),
        }
    return round(G_t, 4), round(G_c, 4), out


# ---- gene-block bootstrap significance (paired: DeaminaFormer vs best-other on a metric) ----
def gene_block_p(metric_fn, pred_df, pred_other, rate, gene, B=1000, seed=0):
    """One-sided p that DeaminaFormer does NOT beat `other` on metric_fn (resample genes w/ replacement).
    metric_fn(pred, rate, sel_idx) -> scalar. Matches stop_table5_full's bootstrap (there B=300)."""
    rng = np.random.default_rng(seed)
    genes, ginv = np.unique(gene, return_inverse=True)
    order = np.argsort(ginv, kind="stable")
    bnd = np.searchsorted(ginv[order], np.arange(len(genes) + 1))
    blocks = [order[bnd[g]:bnd[g + 1]] for g in range(len(genes))]
    diffs = np.empty(B)
    for i in range(B):
        pick = rng.integers(0, len(genes), len(genes))
        sel = np.concatenate([blocks[g] for g in pick])
        diffs[i] = metric_fn(pred_df, rate, sel) - metric_fn(pred_other, rate, sel)
    return float((diffs <= 0).mean())
