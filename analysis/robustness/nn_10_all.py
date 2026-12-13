#!/usr/bin/env python
"""nn_10_all.py -- nearest-training-gene RNA-FM similarity stratification for every panel construct.

Generalises nn_7_rnafm.py from the two development constructs to all whose published out-of-fold
predictions and complete feature store are on this box. For each construct:

  1. per-gene RNA-FM embedding = mean over the gene's covered positions of the 640-d edited-base
     block, mean-centered across genes, L2 normalised. Centering is required: uncentered, gene
     vectors are nearly collinear (median nearest-neighbour cosine 0.9997) and the measure has no
     usable dynamic range.
  2. similarity of each test gene = MAX cosine against the genes ITS OWN fold trained on, using
     the canonical StratifiedGroupKFold(5, shuffle, seed 0) on gene stratified on rate>1%.
  3. quintile bins, and within each bin: AUROC, AUROC matched on coverage decile, the coverage-only
     AUROC in the same cells (the floor), and top-0.1% editing-index enrichment.

GUARD. Each construct's pooled AUROC must reproduce its published value before anything is
reported, because the feature store on this box also holds later re-runs that are NOT the
published predictions (ABEmax's re-run scores 0.7486 against the published 0.7675). A construct
whose pooled AUROC does not match is reported as a mismatch and skipped, never silently used.

Nothing is retrained: these are the published predictions, re-binned.
"""
from __future__ import annotations
import glob, json, os, time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

SEED = 0
NBIN, NDEC, MINCELL = 5, 10, 2000
TOPK = 0.001
DIM = 640
OUT = os.environ.get("WORK", os.path.expanduser("~/curve"))
STORE = os.environ.get("STORE", os.path.expanduser("~/phase4_out"))
PUB = os.path.join(OUT, "pub")

# construct -> (universe dir, published oofpred, published pooled AUROC)
# ABEmax and BE3 use the oofpred uploaded from the repo, which is the published artifact; the
# copies in the store are a later re-run. The rest use the store's own oofpred, which reproduces
# Supplementary Table 1 to three decimals for every one of them.
C = {}


def add(name, oof, auroc, uni=None):
    C[name] = (os.path.join(STORE, uni or f"uni_{name}"), oof, auroc)


add("PRJNA565401_ABEmax", f"{PUB}/uni_PRJNA565401_ABEmax_attn2L_logmse_oofpred.parquet", 0.7675)
add("PRJNA498063", f"{PUB}/uni_PRJNA498063_attn2L_logmse_oofpred.parquet", 0.9356)
for n, a in (("ABEmax_660112", 0.7465), ("miniABEmax-V82G_565401", 0.7427),
             ("E59A-V106W_660634", 0.6736), ("PRJNA811343_ABE8e", 0.8209),
             ("PRJNA811343_ABE9", 0.7165), ("PRJNA811343_ABE9.1", 0.6901),
             ("ABE8e_1086170", 0.7832), ("BE4max_660112", 0.8205),
             ("BE4max-A3A_660112", 0.7719)):
    add(n, f"{STORE}/uni_{n}_attn2L_logmse_oofpred.parquet", a)


def gene_embeddings(name, d):
    cache = os.path.join(OUT, f"geneemb_{name}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return list(z["genes"]), z["E"]
    metas = sorted(glob.glob(os.path.join(d, "meta_*.parquet")))
    ga = pd.concat([pd.read_parquet(m, columns=["gene"]) for m in metas],
                   ignore_index=True).gene.astype(str).values
    ug = sorted(set(ga))
    gid = {g: i for i, g in enumerate(ug)}
    S = np.zeros((len(ug), DIM), np.float64)
    Cn = np.zeros(len(ug), np.int64)
    t0 = time.time()
    for si, m in enumerate(metas):
        g = pd.read_parquet(m, columns=["gene"]).gene.astype(str).values
        code = np.fromiter((gid[x] for x in g), np.int64, len(g))
        R = np.load(m.replace("meta_", "rnafm_").replace(".parquet", ".npy"), mmap_mode="r")
        assert len(R) == len(g), f"{m}: rnafm {len(R)} vs meta {len(g)}"
        for i in range(0, len(g), 200_000):
            np.add.at(S, code[i:i + 200_000], np.asarray(R[i:i + 200_000, :DIM]).astype(np.float64))
            np.add.at(Cn, code[i:i + 200_000], 1)
        if si % 6 == 0:
            print(f"    shard {si+1}/{len(metas)} ({time.time()-t0:.0f}s)", flush=True)
    E = S / np.maximum(Cn, 1)[:, None]
    E = (E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)).astype(np.float32)
    np.savez(cache, genes=np.array(ug, dtype=object), E=E, counts=Cn)
    return ug, E


def run(name):
    d, oofp, expect = C[name]
    if not os.path.isdir(d) or not os.path.exists(oofp):
        print(f"[{name}] SKIP: missing store or oofpred", flush=True)
        return None
    metas = sorted(glob.glob(os.path.join(d, "meta_*.parquet")))
    nrf = len(glob.glob(os.path.join(d, "rnafm_*.npy")))
    if nrf != len(metas) or not metas:
        print(f"[{name}] SKIP: {len(metas)} meta but {nrf} rnafm shards", flush=True)
        return None

    meta = pd.concat([pd.read_parquet(m, columns=["chrom", "pos", "gene", "cov_t", "rate_t"])
                      for m in metas], ignore_index=True)
    oof = pd.read_parquet(oofp)
    if len(oof) != len(meta) or not (oof.pos.values == meta.pos.values).all():
        print(f"[{name}] SKIP: oofpred {len(oof)} vs meta {len(meta)}, or row order differs",
              flush=True)
        return None
    pred = oof.oof_pred.values.astype(float)
    rate = meta.rate_t.values.astype(float)
    cov = meta.cov_t.values.astype(float)
    ybin = (rate > 0.01).astype(int)
    if not 0 < ybin.mean() < 1:
        print(f"[{name}] SKIP: degenerate label", flush=True)
        return None
    pooled = float(roc_auc_score(ybin, pred))
    ok = abs(pooled - expect) < 2e-3
    print(f"\n[{name}] {len(meta):,} sites  pooled AUROC {pooled:.4f} vs published {expect} "
          f"{'OK' if ok else '*** MISMATCH ***'}", flush=True)
    if not ok:
        return {"construct": name, "pooled_auroc": round(pooled, 4), "published": expect,
                "status": "MISMATCH", "bins": []}

    ug, E = gene_embeddings(name, d)
    gid = {g: i for i, g in enumerate(ug)}
    genes = meta.gene.astype(str).values
    gcode = np.fromiter((gid[g] for g in genes), np.int64, len(genes))
    Ec = E - E.mean(0, keepdims=True)
    Ec = Ec / np.maximum(np.linalg.norm(Ec, axis=1, keepdims=True), 1e-9)

    sim = np.full(len(ug), np.nan, np.float32)
    dummy = np.empty((len(meta), 1), np.int8)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(
            dummy, ybin, genes):
        gtr, gte = np.unique(gcode[tr]), np.unique(gcode[te])
        assert not (set(gtr.tolist()) & set(gte.tolist())), "gene leak between folds"
        B = Ec[gtr]
        for i in range(0, len(gte), 2000):
            blk = gte[i:i + 2000]
            sim[blk] = (Ec[blk] @ B.T).max(1)
    s = sim[gcode]

    edges = np.nanpercentile(sim, np.linspace(0, 100, NBIN + 1))
    edges[0] -= 1e-9; edges[-1] += 1e-9
    dec = np.searchsorted(np.percentile(cov, np.linspace(0, 100, NDEC + 1)[1:-1]), cov)
    ed = rate * cov
    rows = []
    for b in range(NBIN):
        m = (s > edges[b]) & (s <= edges[b + 1]) & np.isfinite(s)
        if m.sum() < MINCELL:
            continue
        G = 100 * ed[m].sum() / max(cov[m].sum(), 1e-9)
        k = max(1, int(TOPK * m.sum()))
        top = np.argpartition(-pred[m], k)[:k]
        M = 100 * ed[m][top].sum() / max(cov[m][top].sum(), 1e-9)
        per, perc = [], []
        for dd in range(NDEC):
            c = m & (dec == dd)
            y = ybin[c]
            if c.sum() < MINCELL or y.mean() in (0.0, 1.0):
                continue
            per.append(roc_auc_score(y, pred[c]))
            perc.append(roc_auc_score(y, cov[c]))
        rows.append({"bin": b + 1, "sim_lo": round(float(edges[b]), 5),
                     "sim_hi": round(float(edges[b + 1]), 5), "n": int(m.sum()),
                     "med_cov": round(float(np.median(cov[m])), 1),
                     "auroc": round(float(roc_auc_score(ybin[m], pred[m])), 4),
                     "auroc_covmatched": round(float(np.mean(per)), 4) if per else None,
                     "auroc_cov_floor": round(float(np.mean(perc)), 4) if perc else None,
                     "enr_top0.1pct": round(float(M / max(G, 1e-9)), 3)})
    for r in rows:
        print(f"   bin{r['bin']}  cos {r['sim_lo']:.4f}-{r['sim_hi']:.4f}  n {r['n']:>9,}  "
              f"AUROC {r['auroc']:.4f}  matched {r['auroc_covmatched']}  "
              f"floor {r['auroc_cov_floor']}  enr {r['enr_top0.1pct']:.2f}", flush=True)
    return {"construct": name, "pooled_auroc": round(pooled, 4), "published": expect,
            "status": "OK", "bins": rows}


def main():
    out = [r for r in (run(n) for n in C) if r]
    p = os.path.join(OUT, "nn_rnafm_all.json")
    json.dump(out, open(p, "w"), indent=1)
    print(f"\nWROTE {p}  ({sum(r['status']=='OK' for r in out)} OK of {len(out)})")


if __name__ == "__main__":
    main()
