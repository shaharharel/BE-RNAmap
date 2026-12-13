#!/usr/bin/env python
"""common.py -- shared loaders and metrics for the gene/exon hotspot deliverable.

Everything here is held-out-gene OOF: the canonical full-universe OOF parquets were
produced with 5-fold gene-blocked folds, so the model scoring a gene never trained on it.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OOF = {
    "ABE": "reproduce/out/uni_PRJNA565401_ABEmax_attn2L_logmse_fulluni_oofpred.parquet",
    "CBE": "reproduce/out/uni_PRJNA498063_attn2L_logmse_fulluni_oofpred.parquet",
}
# the construct our OOF universe actually measures, and the BioProject it came from
OOF_CONSTRUCT = {"ABE": ("PRJNA565401", "ABEmax"), "CBE": ("PRJNA498063", "BE3")}

GOLD = {
    "ABE": dict(genes="gold_abe_genes.csv", exons="gold_abe_exons.csv",
                cand="gold_abe_candidates.csv"),
    "CBE": dict(genes="gold_cbe_genes.csv", exons="gold_cbe_exons.csv",
                cand="gold_cbe_candidates.csv"),
}
# the published call, reverse-engineered exactly in gt_definition_audit.py
PUB_TAU, PUB_MINCOUNT = 0.5, 20


def p(*a):
    return os.path.join(ROOT, *a)


def load_gold(editor: str, kind: str) -> pd.DataFrame:
    return pd.read_csv(p("data/levanon_tables/gold", GOLD[editor][kind]))


def load_sites(editor: str) -> pd.DataFrame:
    """Per-position OOF prediction + measured rate/coverage for the canonical universe."""
    df = pq.read_table(p(OOF[editor]),
                       columns=["chrom", "pos", "gene", "oof_pred", "rate_t", "cov_t"]).to_pandas()
    # the head is trained on log1p(100 * rate); invert to a rate in [0, 1]
    df["rate_hat"] = np.expm1(df["oof_pred"].clip(lower=0)) / 100.0
    return df


def exon_annotation() -> pd.DataFrame:
    ex = pd.read_csv(p("data/processed/canonical_coding_exons.csv"))
    ex["exon_id"] = np.arange(len(ex))
    return ex


def join_exons(df: pd.DataFrame, ex: pd.DataFrame) -> pd.DataFrame:
    """Within-gene interval join of positions onto canonical coding exons."""
    exs = ex.sort_values("start").reset_index(drop=True)
    d = df.sort_values("pos").reset_index(drop=True)
    j = pd.merge_asof(
        d, exs[["gene", "start", "end", "exon_id", "chrom"]].rename(columns={"chrom": "ex_chrom"}),
        left_on="pos", right_on="start", by="gene", direction="backward")
    ok = j["end"].notna() & (j["pos"] <= j["end"]) & (j["chrom"] == j["ex_chrom"])
    return j[ok].copy()


def aggregate(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Every candidate aggregation of per-position predictions onto a unit, side by side.

    Nothing is cherry-picked downstream: all of these are scored and reported together.
      pred_mean    mean of the raw log-rate head output
      pred_index   coverage-weighted predicted editing index (Levanon's own aggregation,
                   applied to the predicted rather than the measured rate)
      pred_uw_idx  coverage-FREE predicted index (unweighted mean predicted rate)
      pred_max     single hottest predicted position
      pred_top5    mean of the top 5% of predicted positions (min 1)
      pred_top20   mean of the top 20% of predicted positions
      n_hot_*      count of positions above a global predicted-rate percentile
    """
    g = df.groupby(key, sort=False)
    q90 = df["rate_hat"].quantile(0.90)
    q99 = df["rate_hat"].quantile(0.99)

    def topk(v, frac):
        v = np.sort(v.values)[::-1]
        m = max(1, int(round(frac * len(v))))
        return float(v[:m].mean())

    out = pd.DataFrame({
        "n_sites": g.size(),
        "total_cov": g["cov_t"].sum(),
        "mean_cov": g["cov_t"].mean(),
        "pred_mean": g["oof_pred"].mean(),
        "pred_max": g["oof_pred"].max(),
        "pred_uw_idx": g["rate_hat"].mean() * 100.0,
        "pred_top5": g["rate_hat"].apply(lambda v: 100 * topk(v, 0.05)),
        "pred_top20": g["rate_hat"].apply(lambda v: 100 * topk(v, 0.20)),
        "n_hot_p90": g["rate_hat"].apply(lambda v: float((v >= q90).sum())),
        "n_hot_p99": g["rate_hat"].apply(lambda v: float((v >= q99).sum())),
    })
    num = g.apply(lambda d: float((d.rate_hat * d.cov_t).sum()), include_groups=False)
    den = g["cov_t"].sum().clip(lower=1)
    out["pred_index"] = 100.0 * num / den
    onum = g.apply(lambda d: float((d.rate_t * d.cov_t).sum()), include_groups=False)
    out["obs_index"] = 100.0 * onum / den
    out["frac_hot_p99"] = out["n_hot_p99"] / out["n_sites"]
    out["log_cov"] = np.log1p(out["total_cov"])
    out["log_mean_cov"] = np.log1p(out["mean_cov"])
    return out.reset_index()


# the aggregations that get scored, and the four floors they are scored against
AGGS = ["pred_index", "pred_mean", "pred_uw_idx", "pred_max", "pred_top5", "pred_top20",
        "n_hot_p90", "n_hot_p99", "frac_hot_p99"]
FLOORS = {
    "floor_mean_cov": "log_mean_cov",      # expression proxy: mean depth per target base
    "floor_total_cov": "log_cov",          # sequencing burden proxy
    "floor_n_sites": "n_sites",            # number of covered target bases
    "floor_len": "unit_len",               # unit length in nt
}
REFERENCE = "obs_index"                    # not a model: what measuring it yourself buys


def enrichment(y: np.ndarray, s: np.ndarray, ks=(0.01, 0.05, 0.10)) -> dict:
    """precision@k and enrichment@k (= precision@k / prevalence; 1.0 is chance)."""
    base = float(y.mean())
    order = np.argsort(-s, kind="mergesort")
    out = {}
    for k in ks:
        m = max(1, int(round(k * len(y))))
        prec = float(y[order[:m]].mean())
        out[f"prec@{int(k*100)}pct"] = round(prec, 4)
        out[f"enr@{int(k*100)}pct"] = round(prec / base, 3) if base > 0 else None
        out[f"n@{int(k*100)}pct"] = m
    out["prevalence"] = round(base, 4)
    return out


def boot_auroc(y, s, B=300, seed=0):
    rng = np.random.default_rng(seed)
    pt, n, vals = roc_auc_score(y, s), len(y), []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].min() != y[i].max():
            vals.append(roc_auc_score(y[i], s[i]))
    return (round(float(pt), 4),
            round(float(np.percentile(vals, 2.5)), 4),
            round(float(np.percentile(vals, 97.5)), 4))


def paired_delta(y, s_model, s_floor, B=300, seed=0):
    """Paired bootstrap on the AUROC difference model minus floor (same resamples)."""
    rng = np.random.default_rng(seed)
    pt = roc_auc_score(y, s_model) - roc_auc_score(y, s_floor)
    n, vals = len(y), []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].min() != y[i].max():
            vals.append(roc_auc_score(y[i], s_model[i]) - roc_auc_score(y[i], s_floor[i]))
    return (round(float(pt), 4),
            round(float(np.percentile(vals, 2.5)), 4),
            round(float(np.percentile(vals, 97.5)), 4))


def coverage_matched_enrichment(y, s, strat, nbins=10, ks=(0.01, 0.10)):
    """Sharp-end lift at matched coverage.

    Within each coverage decile, take the top k fraction by score, pool those picks across
    deciles, and compare the precision of the pooled pick with the prevalence over the same
    deciles. Because every pick competes only against units of comparable depth, a score that
    merely tracks coverage gets no credit, and unlike a within-stratum AUROC this is a
    precision at the sharp end rather than an average over all pairs.
    """
    q = pd.qcut(pd.Series(strat), nbins, labels=False, duplicates="drop").values
    out = {}
    for k in ks:
        picked, pool = [], []
        for b in np.unique(q[~pd.isna(q)]):
            m = np.where(q == b)[0]
            if len(m) < 10:
                continue
            o = m[np.argsort(-s[m], kind="mergesort")]
            t = max(1, int(round(k * len(m))))
            picked.append(y[o[:t]])
            pool.append(y[m])
        if not picked:
            out[f"covmatched_prec@{int(k*100)}pct"] = None
            continue
        pk = np.concatenate(picked)
        pl = np.concatenate(pool)
        base = float(pl.mean())
        out[f"covmatched_prec@{int(k*100)}pct"] = round(float(pk.mean()), 4)
        out[f"covmatched_enr@{int(k*100)}pct"] = round(float(pk.mean() / base), 3) if base else None
        out[f"covmatched_n@{int(k*100)}pct"] = int(len(pk))
    return out


def within_strata_auroc(y, s, strat, nbins=10):
    """Coverage-matched AUROC: pool concordant/discordant pairs only WITHIN a stratum.

    This is the honest version of 'beats coverage', because it never compares a deeply
    sequenced gene to a shallow one.
    """
    q = pd.qcut(pd.Series(strat), nbins, labels=False, duplicates="drop").values
    num = den = 0.0
    for b in np.unique(q[~pd.isna(q)]):
        m = q == b
        yy, ss = y[m], s[m]
        if yy.min() == yy.max():
            continue
        pos, neg = ss[yy == 1], ss[yy == 0]
        w = len(pos) * len(neg)
        num += roc_auc_score(yy, ss) * w
        den += w
    return round(float(num / den), 4) if den else None
