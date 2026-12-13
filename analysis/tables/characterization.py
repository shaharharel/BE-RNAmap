#!/usr/bin/env python3
"""characterization.py -- Supplementary Table tab:characterization (Table 6).

Two claims, ported from experiments/phase6_followups/p1e_within_expression.py (+ p1b_conservation_trend.py):
  (1) Within-expression-decile enrichment: bin every covered site by its host-gene expression decile
      (log total gene coverage); WITHIN each decile re-rank by BE-RNAmap and measure the top-K editing
      -index enrichment. Report the MEDIAN [MIN] across the 10 deciles at K in {0.1%, 0.5%, 1%}. >1 in every
      decile => the site ranking carries information beyond host-gene expression.
  (2) phyloP partial correlation: partial Spearman(oof_pred, phyloP | log coverage). ~0 => conservation-blind.

Only claim (1) needs the shared preds. Claim (2) needs the hg38.phyloP100way bigWig; if absent it is emitted
as a BLOCKER (the enrichment cells still reproduce).

One-liner:
  python reproduce/analyses/characterization.py --preds reproduce/_data/cbe_persite_oof.parquet --editor CBE
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import _lib as L
C = L.C
TIERS = [("0.1%", 0.001), ("0.5%", 0.005), ("1%", 0.01)]
SUB_PER_DECILE = 30000


def within_decile(j: pd.DataFrame):
    gtot = j.groupby("gene")["cov_t"].sum()
    gene_expr = np.log1p(j["gene"].map(gtot).values)
    edec = C._decile(gene_expr, 10)
    pred = j["oof_pred"].values; rate = j["rate_t"].values.astype(float)
    out = {}
    for name, K in TIERS:
        per = []
        for d in range(10):
            mm = edec == d
            if int(mm.sum()) < 200:
                per.append(None); continue
            r = rate[mm]; p = pred[mm]
            thr = np.quantile(p, 1 - K); panel = p >= thr
            base = max(r.mean(), 1e-12)
            per.append(float(r[panel].mean() / base) if panel.sum() else None)
        vals = [v for v in per if v is not None]
        out[name] = {"median": round(float(np.median(vals)), 3) if vals else None,
                     "min": round(float(np.min(vals)), 3) if vals else None,
                     "per_decile": [None if v is None else round(v, 3) for v in per]}
    return out


def phylop_partial(j: pd.DataFrame, editor: str):
    path, blk = L.need("PHYLOP")
    if path is None:
        return None, blk
    try:
        import pyBigWig
    except ImportError:
        return None, {"annotation": "PHYLOP", "needed_source": "pip install pyBigWig"}
    dec = C._decile(j["oof_pred"].values, 10)
    rng = np.random.default_rng(0); keep = []
    for i in range(10):
        idx = np.where(dec == i)[0]
        keep.append(rng.choice(idx, min(SUB_PER_DECILE, len(idx)), replace=False))
    s = j.iloc[np.sort(np.concatenate(keep))].reset_index(drop=True)
    bw = pyBigWig.open(path)
    pv = np.full(len(s), np.nan)
    for i, (c, p) in enumerate(zip(s.chrom.values, s.pos.values)):
        try:
            v = bw.values(c, int(p) - 1, int(p))
            pv[i] = v[0] if v and v[0] == v[0] else np.nan
        except (RuntimeError, ValueError):
            pass
    bw.close()
    ok = ~np.isnan(pv); s = s[ok].reset_index(drop=True); pv = pv[ok]
    rho = C.partial_spearman(s["oof_pred"].values, pv, np.log1p(s.cov_t.values))
    return round(float(rho), 3), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default=None)
    ap.add_argument("--editor", required=True, choices=["CBE", "ABE", "ADAR"])
    a = ap.parse_args()
    preds = a.preds or L.DEFAULT_PREDS[a.editor]
    j = L.load_preds(preds, a.editor)
    wd = within_decile(j)
    cells, blockers = {}, []
    for name in ["0.1%", "0.5%", "1%"]:
        cells[f"{name}.median"] = wd[name]["median"]
        cells[f"{name}.min"] = wd[name]["min"]
    rho, blk = phylop_partial(j, a.editor)
    cells["phylop"] = rho if rho is not None else L.BLOCKED
    if blk:
        blockers.append(blk)
    L.emit("characterization", a.editor, "tab:characterization", cells, blockers,
           meta={"n": int(len(j)), "preds": preds, "within_decile": wd})


if __name__ == "__main__":
    main()
