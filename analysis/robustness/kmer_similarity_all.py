#!/usr/bin/env python
"""kmer_similarity_all.py -- direct 13-mer containment similarity stratification for ALL FOURTEEN
constructs, so panel B of Figure S4 covers the same panel as panel A.

WHY A SECOND MEASURE AT ALL. The RNA-FM similarity in rnafm_similarity.py / rnafm_similarity_adar.py is computed in
the model's own representation: block 0 of the stored multipool vector is literally one of the six
tokens the trunk consumes. Binning on it therefore partly bins on a feature the model uses, which
makes it the conservative choice for asking "does performance depend on similarity" but a poor
choice for asking "is this just homology". Canonical k-mer containment is raw sequence and shares
nothing with the model, so the two answer different questions and are reported side by side.

METHOD, identical to kmer_similarity.py, which ran the two development constructs:
  per gene, canonical 13-mers (min of forward and reverse-complement 2-bit encoding), splitmix64
  hashed, FracMinHash-subsampled at 1/8, deduplicated; k-mers carried by more than MAXG genes are
  dropped as repeats rather than homology. A test gene's similarity is the maximum, over the genes
  ITS OWN fold trained on, of |K(test) & K(train)| / |K(test)|. Folds are the canonical
  StratifiedGroupKFold(5, shuffle, seed 0) on gene stratified on rate>1%, recomputed in stored meta
  row order, which is the order the oofpred parquet was written in. Nothing is retrained.

WHAT IS ADDED HERE over kmer_similarity.py: the coverage-decile matching of coverage_matching.py is folded
in, so each quintile reports the coverage-matched AUROC and the coverage-only AUROC in the same
cells. Without that control the least-similar quintile's result is uninterpretable, because that
quintile is also systematically the deepest-covered.

GUARD. Each construct's pooled AUROC must reproduce its published value or the construct is
reported as a mismatch and excluded, never silently used.

The gene sketches depend only on the CDS, not on the construct, so they are built ONCE over the
union of genes and reused across all fourteen.
"""
from __future__ import annotations
import glob, json, os, sys, time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

SP = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SP)
import kmer_similarity as S                       # kmer_hashes / nn_k21 / read_fa; its main() is guarded

SEED = 0
NBIN, NDEC, MINCELL = 5, 10, 2000
TOPK = 0.001
UNI = os.path.join(SP, "uni")

# construct -> published pooled AUROC (universe_summary_table). The three ADAR constructs use the
# focal head, so their oofpred filename differs.
PUB = {"PRJNA565401_ABEmax": 0.7675, "PRJNA498063": 0.9356, "ABEmax_660112": 0.7465,
       "miniABEmax-V82G_565401": 0.7427, "E59A-V106W_660634": 0.6736,
       "PRJNA811343_ABE8e": 0.8209, "ABE8e_1086170": 0.7832, "PRJNA811343_ABE9": 0.7165,
       "PRJNA811343_ABE9.1": 0.6901, "BE4max_660112": 0.8205, "BE4max-A3A_660112": 0.7719,
       "REPAIR": 0.7977, "RECODE": 0.758, "PRJNA1112529": 0.6691}


def load_construct(name):
    """meta + out-of-fold prediction, in the stored row order, or None."""
    d = os.path.join(UNI, name)
    metas = sorted(glob.glob(os.path.join(d, "meta_*.parquet")))
    oofp = os.path.join(d, "oof.parquet")
    if not metas or not os.path.exists(oofp):
        print(f"[{name}] SKIP: {len(metas)} meta shards, oof present {os.path.exists(oofp)}")
        return None
    meta = pd.concat([pd.read_parquet(m, columns=["chrom", "pos", "gene", "cov_t", "rate_t"])
                      for m in metas], ignore_index=True)
    oof = pd.read_parquet(oofp)
    if len(oof) != len(meta) or not (oof.pos.values == meta.pos.values).all():
        print(f"[{name}] SKIP: oofpred {len(oof):,} vs meta {len(meta):,}, or row order differs")
        return None
    return meta, oof.oof_pred.values.astype(float)


def run(name, seqs, sketch):
    got = load_construct(name)
    if got is None:
        return None
    meta, pred = got
    rate = meta.rate_t.values.astype(float)
    cov = meta.cov_t.values.astype(float)
    ybin = (rate > 0.01).astype(int)
    genes = meta.gene.astype(str).values
    if not 0 < ybin.mean() < 1:
        print(f"[{name}] SKIP: degenerate label")
        return None
    pooled = float(roc_auc_score(ybin, pred))
    ok = abs(pooled - PUB[name]) < 2e-3
    print(f"\n[{name}] {len(meta):,} sites  pooled AUROC {pooled:.4f} vs published {PUB[name]} "
          f"{'OK' if ok else '*** MISMATCH ***'}", flush=True)
    if not ok:
        return {"construct": name, "pooled_auroc": round(pooled, 4), "published": PUB[name],
                "status": "MISMATCH", "bins": []}

    ug, gid, hidx, hgene, nk = sketch
    gcode = np.array([gid.get(g, -1) for g in genes], np.int64)
    have = gcode >= 0
    print(f"  CDS available for {have.mean()*100:.1f}% of positions", flush=True)

    sim = {}
    dummy = np.empty((len(meta), 1), np.int8)
    for f, (tr, te) in enumerate(StratifiedGroupKFold(
            5, shuffle=True, random_state=SEED).split(dummy, ybin, genes)):
        gtr = np.unique(gcode[tr][gcode[tr] >= 0])
        gte = np.unique(gcode[te][gcode[te] >= 0])
        assert not (set(gtr.tolist()) & set(gte.tolist())), "fold leaks a gene"
        d, drop = S.nn_k21(gte, gtr, hidx, hgene, nk)
        sim.update(d)
        print(f"  fold{f}: {len(gte):,} test vs {len(gtr):,} train genes "
              f"({drop:,} repeat k-mers dropped)", flush=True)
    s = np.array([sim.get(c, np.nan) if c >= 0 else np.nan for c in gcode])

    gl = pd.DataFrame({"g": gcode, "s": s})[have].drop_duplicates("g")
    edges = np.nanpercentile(gl.s, np.linspace(0, 100, NBIN + 1))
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
        for dd in range(NDEC):                      # coverage-decile matching, as in nn_4_covmatch
            c = m & (dec == dd)
            y = ybin[c]
            if c.sum() < MINCELL or y.mean() in (0.0, 1.0):
                continue
            per.append(roc_auc_score(y, pred[c]))
            perc.append(roc_auc_score(y, cov[c]))
        rows.append({"bin": b + 1, "sim_lo": round(float(edges[b]), 5),
                     "sim_hi": round(float(edges[b + 1]), 5), "n": int(m.sum()),
                     "n_genes": int(len(np.unique(gcode[m]))),
                     "med_cov": round(float(np.median(cov[m])), 1),
                     "auroc": round(float(roc_auc_score(ybin[m], pred[m])), 4),
                     "auroc_covmatched": round(float(np.mean(per)), 4) if per else None,
                     "auroc_cov_floor": round(float(np.mean(perc)), 4) if perc else None,
                     "enr_top0.1pct": round(float(M / max(G, 1e-9)), 3)})
        r = rows[-1]
        print(f"   bin{r['bin']}  cont {r['sim_lo']:.4f}-{r['sim_hi']:.4f}  n {r['n']:>9,}  "
              f"AUROC {r['auroc']:.4f}  matched {r['auroc_covmatched']}  "
              f"floor {r['auroc_cov_floor']}  enr {r['enr_top0.1pct']:.2f}", flush=True)
    return {"construct": name, "pooled_auroc": round(pooled, 4), "published": PUB[name],
            "status": "OK", "k": S.K21, "bins": rows}


def build_sketch(seqs, names):
    """one sketch over the union of genes seen by any construct: the CDS does not change."""
    want = set()
    for n in names:
        d = os.path.join(UNI, n)
        for m in sorted(glob.glob(os.path.join(d, "meta_*.parquet"))):
            want.update(pd.read_parquet(m, columns=["gene"]).gene.astype(str).unique().tolist())
    ug = sorted(g for g in want if g in seqs)
    print(f"[sketch] {len(want):,} genes seen, CDS for {len(ug):,}; hashing k={S.K21} ...",
          flush=True)
    t0 = time.time()
    gid = {g: i for i, g in enumerate(ug)}
    hs = [S.kmer_hashes(seqs[g]) for g in ug]
    nk = np.array([len(h) for h in hs], np.float64)
    hidx = np.concatenate(hs) if hs else np.empty(0, np.uint64)
    hgene = np.concatenate([np.full(len(h), i, np.int64) for i, h in enumerate(hs)])
    o = np.argsort(hidx, kind="stable")
    print(f"[sketch] {len(hidx):,} subsampled {S.K21}-mers, median {int(np.median(nk))} per gene "
          f"({time.time()-t0:.0f}s)", flush=True)
    return ug, gid, hidx[o], hgene[o], nk


def main():
    names = [n for n in PUB if os.path.isdir(os.path.join(UNI, n))]
    seqs = S.read_fa(os.path.join(SP, "cds.fa"))
    print(f"[cds] {len(seqs):,} gene sequences loaded", flush=True)
    sketch = build_sketch(seqs, names)
    out = [r for r in (run(n, seqs, sketch) for n in names) if r]
    p = os.path.join(SP, "nn_k13_all.json")
    json.dump(out, open(p, "w"), indent=1)
    print(f"\nWROTE {p}  ({sum(r['status'] == 'OK' for r in out)} OK of {len(out)})")


if __name__ == "__main__":
    main()
