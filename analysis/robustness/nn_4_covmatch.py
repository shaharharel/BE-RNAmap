#!/usr/bin/env python
"""nn_4_covmatch.py -- the control the similarity stratification needs.

THE CONFOUNDER. In nn_2_strat the least-similar quintile is also the DEEPEST covered (ABEmax
median 177x against 68x, BE3 1068x against 496x). Deeper coverage means a less noisy measured
rate, hence an easier label, so "performance is as good in the least-similar bin" could be a
coverage artifact rather than evidence of generalisation.

WHAT THIS DOES. It compares similarity bins at MATCHED coverage: positions are split into global
coverage deciles, AUROC is computed inside every (similarity bin, coverage decile) cell, and each
similarity bin is summarised by the unweighted mean over deciles. Coverage is then held
approximately constant across the bins being compared, so a surviving difference cannot be
attributed to depth. Cells with too few positions or a degenerate label are dropped and counted.

Reported per similarity bin: the coverage-matched mean AUROC, the raw (unmatched) AUROC for
contrast, and the coverage-only AUROC inside the same cells, which should sit near 0.5 once depth
is matched and is the check that the matching worked.
"""
from __future__ import annotations
import glob, json, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

SP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SP)
import nn_2_strat as S                      # helpers only; its main() is guarded

NBIN, NDEC, MINCELL = 5, 10, 2000


def sim_per_position(name, seqs, k):
    uni, oofp = S.UNIS[name]
    metas = sorted(glob.glob(os.path.join(uni, "meta_*.parquet")))
    meta = pd.concat([pd.read_parquet(m, columns=["chrom", "pos", "gene", "cov_t", "rate_t"])
                      for m in metas], ignore_index=True)
    oof = pd.read_parquet(oofp)
    assert len(oof) == len(meta) and (oof.pos.values == meta.pos.values).all()
    genes = meta.gene.astype(str).values
    ybin = (meta.rate_t.values > 0.01).astype(int)
    ug = sorted(set(genes))
    gid = {g: i for i, g in enumerate(ug)}
    gcode = np.array([gid[g] for g in genes], np.int64)

    hs = [S.kmer_hashes(seqs[g], k) for g in ug]
    nk = np.array([len(h) for h in hs], np.float64)
    hidx = np.concatenate(hs); hgene = np.concatenate(
        [np.full(len(h), i, np.int64) for i, h in enumerate(hs)])
    o = np.argsort(hidx, kind="stable"); hidx, hgene = hidx[o], hgene[o]

    sim = {}
    dummy = np.empty((len(meta), 1), np.int8)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=S.SEED).split(
            dummy, ybin, genes):
        gtr = np.unique(gcode[tr]); gte = np.unique(gcode[te])
        assert not (set(gtr) & set(gte))
        d, _ = S.nn_k21(gte, gtr, hidx, hgene, nk)
        sim.update(d)
    s = np.array([sim[c] for c in gcode])
    return meta, oof.oof_pred.values.astype(float), ybin, s, gcode


def main():
    k = int(os.environ.get("KSIZE", 13))
    seqs = S.read_fa(os.path.join(SP, "cds.fa"))
    out = []
    for name in S.UNIS:
        meta, pred, ybin, s, gcode = sim_per_position(name, seqs, k)
        cov = meta.cov_t.values.astype(float)
        gl = pd.DataFrame({"g": gcode, "s": s}).drop_duplicates("g")
        edges = np.nanpercentile(gl.s, np.linspace(0, 100, NBIN + 1))
        edges[0] -= 1e-9; edges[-1] += 1e-9
        dec = np.searchsorted(np.percentile(cov, np.linspace(0, 100, NDEC + 1)[1:-1]), cov)

        print(f"\n[{name}] k={k}  {len(meta):,} sites   "
              f"pooled AUROC {roc_auc_score(ybin, pred):.4f}", flush=True)
        print(f"  {'bin':>3} {'sim range':>17} {'sites':>10} {'medcov':>7} "
              f"{'raw AUROC':>10} {'cov-matched':>12} {'cov-only':>9} {'cells':>6}")
        rows = []
        for b in range(NBIN):
            m = (s > edges[b]) & (s <= edges[b + 1]) & np.isfinite(s)
            if m.sum() < MINCELL:
                continue
            per, perc, used = [], [], 0
            for d in range(NDEC):
                c = m & (dec == d)
                y = ybin[c]
                if c.sum() < MINCELL or y.mean() in (0.0, 1.0):
                    continue
                per.append(roc_auc_score(y, pred[c]))
                perc.append(roc_auc_score(y, cov[c]))
                used += 1
            r = {"bin": b + 1, "sim_lo": round(float(edges[b]), 5),
                 "sim_hi": round(float(edges[b + 1]), 5), "n": int(m.sum()),
                 "med_cov": round(float(np.median(cov[m])), 1),
                 "auroc_raw": round(float(roc_auc_score(ybin[m], pred[m])), 4),
                 "auroc_covmatched": round(float(np.mean(per)), 4) if per else None,
                 "auroc_cov_in_cells": round(float(np.mean(perc)), 4) if perc else None,
                 "cells_used": used}
            rows.append(r)
            print(f"  {r['bin']:>3} {r['sim_lo']:>8.4f}-{r['sim_hi']:<8.4f} {r['n']:>10,} "
                  f"{r['med_cov']:>7.1f} {r['auroc_raw']:>10.4f} "
                  f"{r['auroc_covmatched']:>12.4f} {r['auroc_cov_in_cells']:>9.4f} "
                  f"{r['cells_used']:>6}")
        out.append({"construct": name, "k": k, "bins": rows})
    json.dump(out, open(os.path.join(SP, f"nn_covmatch_k{k}.json"), "w"), indent=1)
    print(f"\nWROTE {os.path.join(SP, f'nn_covmatch_k{k}.json')}")


if __name__ == "__main__":
    main()
