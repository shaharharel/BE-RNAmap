#!/usr/bin/env python
"""nn_7_rnafm.py -- the SECOND similarity measure: nearest-training-gene RNA-FM embedding similarity.

The k-mer containment measure (nn_2_strat) asks about literal shared subsequence. This asks the
question in the model's own representation space: is a held-out gene's performance explained by
how close it sits, in RNA-FM space, to the nearest gene the model trained on? If the answer were
yes, the generalisation claim would be weak in exactly the way that matters.

HOW THE GENE EMBEDDING IS BUILT. Each universe position already carries a 2560-d multipool RNA-FM
vector. The first 640 dims are the edited-base block, which is the flagship representation. A
gene's embedding is the mean of that block over all of the gene's covered positions, then L2
normalised, so gene similarity is a cosine. Positions are what RNA-FM was computed on, so this is
an aggregation of the real stored embeddings, not a re-embedding.

HOW SIMILARITY IS DEFINED. Identical in structure to the k-mer measure so the two are comparable:
for every test gene, against ONLY the genes its own fold trained on, the MAXIMUM cosine over
training genes. Nearest neighbour, not average.

WHAT IS HELD FIXED. The folds are regenerated with the one canonical splitter, StratifiedGroupKFold
(5, shuffle, seed 0) on gene stratified on rate>1%, in stored meta row order, and the oofpred row
order is asserted against meta. Nothing is retrained: these are the published predictions re-binned.

THE CONTROL. As in nn_4_covmatch, each similarity bin also reports AUROC computed inside
(similarity bin, coverage decile) cells and averaged unweighted over deciles, because the
least-similar genes are also the deepest covered and that confound would otherwise be read as
generalisation.

Pass 1 (the expensive one) streams the rnafm shards once per universe and caches the per-gene
embedding matrix, so re-running the stratification is free.
"""
from __future__ import annotations
import glob, json, os, sys, time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

SEED = 0
NBIN, NDEC, MINCELL = 5, 10, 2000
TOPK = 0.001
DIM = 640                      # edited-base block of the 2560-d multipool vector
OUT = os.environ.get("WORK", os.path.expanduser("~/curve"))
STORE = os.environ.get("STORE", os.path.expanduser("~/phase4_out"))

UNIS = {
    "PRJNA565401_ABEmax": f"{STORE}/uni_PRJNA565401_ABEmax",
    "PRJNA498063": f"{STORE}/uni_PRJNA498063",
}
# The PUBLISHED out-of-fold predictions, uploaded from the repo. The copies sitting in the feature
# store on this box are a later re-run (pooled AUROC 0.7486, not the published 0.7675) and must NOT
# be used here: the whole point is to re-bin the predictions the paper reports.
PUB = os.path.join(OUT, "pub")
OOF = {
    "PRJNA565401_ABEmax": f"{PUB}/uni_PRJNA565401_ABEmax_attn2L_logmse_oofpred.parquet",
    "PRJNA498063": f"{PUB}/uni_PRJNA498063_attn2L_logmse_oofpred.parquet",
}
# pooled AUROC each published file must reproduce, as a guard against silently using the wrong one
EXPECT = {"PRJNA565401_ABEmax": 0.7675, "PRJNA498063": 0.9353}


# ------------------------------------------------------------------ pass 1: per-gene embeddings
def gene_embeddings(name):
    cache = os.path.join(OUT, f"geneemb_{name}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return list(z["genes"]), z["E"]
    d = UNIS[name]
    metas = sorted(glob.glob(os.path.join(d, "meta_*.parquet")))
    genes_all = pd.concat([pd.read_parquet(m, columns=["gene"]) for m in metas],
                          ignore_index=True).gene.astype(str).values
    ug = sorted(set(genes_all))
    gid = {g: i for i, g in enumerate(ug)}
    S = np.zeros((len(ug), DIM), np.float64)
    C = np.zeros(len(ug), np.int64)
    t0 = time.time()
    off = 0
    for si, m in enumerate(metas):
        g = pd.read_parquet(m, columns=["gene"]).gene.astype(str).values
        code = np.fromiter((gid[x] for x in g), np.int64, len(g))
        R = np.load(m.replace("meta_", "rnafm_").replace(".parquet", ".npy"), mmap_mode="r")
        assert len(R) == len(g), f"{m}: rnafm {len(R)} vs meta {len(g)}"
        CH = 200_000
        for i in range(0, len(g), CH):
            blk = np.asarray(R[i:i + CH, :DIM]).astype(np.float64)
            np.add.at(S, code[i:i + CH], blk)      # scatter-add is the whole cost here
            np.add.at(C, code[i:i + CH], 1)
        off += len(g)
        print(f"    shard {si+1}/{len(metas)}  rows {off:,}  ({time.time()-t0:.0f}s)", flush=True)
    E = S / np.maximum(C, 1)[:, None]
    nrm = np.linalg.norm(E, axis=1, keepdims=True)
    E = (E / np.maximum(nrm, 1e-9)).astype(np.float32)
    np.savez(cache, genes=np.array(ug, dtype=object), E=E, counts=C)
    print(f"  cached {cache}  ({len(ug):,} genes)", flush=True)
    return ug, E


# ------------------------------------------------------------------ metrics
def binmetrics(pred, rate, cov, ybin):
    ed = rate * cov
    G = 100 * ed.sum() / max(cov.sum(), 1e-9)
    k = max(1, int(TOPK * len(pred)))
    top = np.argpartition(-pred, k)[:k]
    M = 100 * ed[top].sum() / max(cov[top].sum(), 1e-9)
    out = {"n": int(len(pred)), "med_cov": round(float(np.median(cov)), 1),
           "global_index": round(float(G), 4),
           "enr_top0.1pct": round(float(M / max(G, 1e-9)), 3)}
    if 0 < ybin.mean() < 1:
        out["auroc"] = round(float(roc_auc_score(ybin, pred)), 4)
        out["auroc_cov"] = round(float(roc_auc_score(ybin, cov)), 4)
        out["margin"] = round(out["auroc"] - out["auroc_cov"], 4)
    return out


def run(name):
    print(f"\n[{name}] building gene embeddings", flush=True)
    ug, E = gene_embeddings(name)
    gid = {g: i for i, g in enumerate(ug)}

    d = UNIS[name]
    metas = sorted(glob.glob(os.path.join(d, "meta_*.parquet")))
    meta = pd.concat([pd.read_parquet(m, columns=["chrom", "pos", "gene", "cov_t", "rate_t"])
                      for m in metas], ignore_index=True)
    oof = pd.read_parquet(OOF[name])
    assert len(oof) == len(meta), f"{name}: oofpred {len(oof)} vs meta {len(meta)}"
    assert (oof.pos.values == meta.pos.values).all(), f"{name}: oofpred not in meta row order"
    pred = oof.oof_pred.values.astype(float)
    rate = meta.rate_t.values.astype(float)
    cov = meta.cov_t.values.astype(float)
    ybin = (rate > 0.01).astype(int)
    genes = meta.gene.astype(str).values
    gcode = np.fromiter((gid[g] for g in genes), np.int64, len(genes))
    pooled_auc = float(roc_auc_score(ybin, pred))
    print(f"  {len(meta):,} sites, {len(ug):,} genes, pooled AUROC {pooled_auc:.4f} "
          f"(published {EXPECT[name]})", flush=True)
    assert abs(pooled_auc - EXPECT[name]) < 2e-3, (
        f"{name}: pooled AUROC {pooled_auc:.4f} does not match the published "
        f"{EXPECT[name]}; this is not the published prediction file")

    # TWO embedding spaces. Raw mean-pooled RNA-FM gene vectors are nearly collinear (all pairwise
    # cosines above 0.99), because a large shared component dominates the mean, so the raw cosine
    # has almost no dynamic range and its quintiles mostly split noise. Centering removes that
    # shared component and is the measure to read; the raw one is kept for transparency.
    Ec = E - E.mean(0, keepdims=True)
    Ec = Ec / np.maximum(np.linalg.norm(Ec, axis=1, keepdims=True), 1e-9)
    out_meas = []
    for meas, EM in (("rnafm_cosine_raw", E), ("rnafm_cosine_centered", Ec)):
        print(f"\n  --- measure: {meas} ---", flush=True)
        out_meas.append(stratify(meas, EM, meta, pred, rate, cov, ybin, genes, gcode, len(ug)))
    return {"construct": name, "pooled_auroc": round(pooled_auc, 4), "measures": out_meas}


def stratify(meas, E, meta, pred, rate, cov, ybin, genes, gcode, ngene):
    sim = np.full(ngene, np.nan, np.float32)
    dummy = np.empty((len(meta), 1), np.int8)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(
            dummy, ybin, genes):
        gtr = np.unique(gcode[tr]); gte = np.unique(gcode[te])
        assert not (set(gtr.tolist()) & set(gte.tolist())), "gene leak between folds"
        # max cosine of each test gene against this fold's TRAINING genes only
        B = E[gtr]
        for i in range(0, len(gte), 2000):
            blk = gte[i:i + 2000]
            sim[blk] = (E[blk] @ B.T).max(1)
    s = sim[gcode]
    print(f"  cosine spread over genes: min {np.nanmin(sim):.5f} "
          f"median {np.nanmedian(sim):.5f} max {np.nanmax(sim):.5f}", flush=True)

    edges = np.nanpercentile(sim, np.linspace(0, 100, NBIN + 1))
    edges[0] -= 1e-9; edges[-1] += 1e-9
    dec = np.searchsorted(np.percentile(cov, np.linspace(0, 100, NDEC + 1)[1:-1]), cov)

    print(f"  {'bin':>3} {'cosine range':>19} {'sites':>10} {'medcov':>8} {'AUROC':>8} "
          f"{'cov-matched':>12} {'cov-only':>9} {'enr@0.1%':>9}", flush=True)
    rows = []
    for b in range(NBIN):
        m = (s > edges[b]) & (s <= edges[b + 1]) & np.isfinite(s)
        if m.sum() < MINCELL:
            continue
        r = binmetrics(pred[m], rate[m], cov[m], ybin[m])
        per, perc = [], []
        for dd in range(NDEC):
            c = m & (dec == dd)
            y = ybin[c]
            if c.sum() < MINCELL or y.mean() in (0.0, 1.0):
                continue
            per.append(roc_auc_score(y, pred[c]))
            perc.append(roc_auc_score(y, cov[c]))
        r.update({"bin": b + 1, "sim_lo": round(float(edges[b]), 5),
                  "sim_hi": round(float(edges[b + 1]), 5),
                  "auroc_covmatched": round(float(np.mean(per)), 4) if per else None,
                  "auroc_cov_in_cells": round(float(np.mean(perc)), 4) if perc else None,
                  "cells_used": len(per)})
        rows.append(r)
        print(f"  {r['bin']:>3} {r['sim_lo']:>9.5f}-{r['sim_hi']:<9.5f} {r['n']:>10,} "
              f"{r['med_cov']:>8.1f} {r['auroc']:>8.4f} {r['auroc_covmatched']:>12.4f} "
              f"{r['auroc_cov_in_cells']:>9.4f} {r['enr_top0.1pct']:>9.3f}", flush=True)
    return {"measure": meas, "bins": rows}


def main():
    out = [run(n) for n in UNIS]
    p = os.path.join(OUT, "nn_rnafm_strat.json")
    json.dump(out, open(p, "w"), indent=1)
    print(f"\nWROTE {p}")


if __name__ == "__main__":
    main()
