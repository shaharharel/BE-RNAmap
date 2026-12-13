#!/usr/bin/env python
"""kmer_similarity.py -- is the out-of-fold performance driven by near-duplicate training genes?

THE QUESTION. Held-out-gene evaluation excludes a test gene by NAME. It does not exclude that
gene's paralogues, so it is fair to ask whether the model generalises or merely recognises a
close relative it trained on. This script answers it by stratifying the PUBLISHED
out-of-fold predictions by how similar each test gene is to its nearest neighbour in the genes that
its own fold trained on.

MEASURES, both computed per test gene against that fold's TRAINING genes only, taking the maximum:
  k21  = containment of the test gene's canonical 21-mers in the single most similar training gene,
         i.e. shared / total. Long exact k-mer sharing is the homology signal (the Mash/sourmash
         proxy for alignment identity), so this is the strict measure the question asks for.
         Canonical k-mers are FracMinHash-subsampled at 1/8, which is unbiased for containment.
  k4   = cosine between 256-dimensional 4-mer composition profiles. Coarse sequence composition,
         the simple fallback. Reported alongside because it answers a weaker question and should
         NOT be read as homology.

WHAT IS HELD FIXED. The folds are recomputed with the one canonical splitter, StratifiedGroupKFold
(5, shuffle, seed 0) on gene stratified on rate>1%, in the stored meta row order, which is the
order the oofpred parquet was written in. So bin membership is derived from the same partition that
produced the predictions being scored; nothing is retrained.

THE CONTROL THAT MAKES IT INTERPRETABLE. A low-similarity bin could look worse simply because its
genes are shallower or less edited. Every bin therefore reports a coverage-only AUROC on the
identical positions, and the model-minus-coverage margin. The claim "generalisation is real" needs
that margin to survive in the least-similar bin, not merely the pooled AUROC to be high.

Repeat-driven k-mers (present in more than MAXG genes) are dropped from the k21 index, with the
dropped fraction printed, because a low-complexity tract shared by hundreds of genes is not
evidence of homology.
"""
from __future__ import annotations
import glob, json, os
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

SP = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("BERNAMAP_REPO", os.getcwd())
SEED = 0
K21, FRAC, MAXG = 21, 8, 200
NBIN = 5
TOPK = 0.001

UNIS = {
    "PRJNA565401_ABEmax": (f"{ROOT}/experiments/phase4_arch/out/uni_PRJNA565401_ABEmax",
                           f"{ROOT}/experiments/phase4_arch/out/"
                           f"uni_PRJNA565401_ABEmax_attn2L_logmse_oofpred.parquet"),
    "PRJNA498063": (f"{ROOT}/experiments/phase4_arch/out/uni_PRJNA498063",
                    f"{ROOT}/experiments/phase4_arch/out/"
                    f"uni_PRJNA498063_attn2L_logmse_oofpred.parquet"),
}
MAP = np.full(256, 255, np.uint8)
for i, c in enumerate("ACGT"):
    MAP[ord(c)] = i


# ----------------------------------------------------------------- sequence sketches
def read_fa(path):
    seqs, g, buf = {}, None, []
    with open(path) as fh:
        for line in fh:
            if line[0] == ">":
                if g:
                    seqs[g] = "".join(buf)
                g, buf = line[1:].strip(), []
            else:
                buf.append(line.strip())
    if g:
        seqs[g] = "".join(buf)
    return seqs


def codes(seq):
    a = MAP[np.frombuffer(seq.encode(), np.uint8)]
    return a


def kmer_hashes(seq, k=K21):
    """canonical k-mer 64-bit hashes, FracMinHash-subsampled at 1/FRAC, unique."""
    a = codes(seq)
    if len(a) < k:
        return np.empty(0, np.uint64)
    ok = a < 4
    # rolling 2-bit encode; windows containing a non-ACGT base are dropped
    n = len(a) - k + 1
    idx = np.arange(n)[:, None] + np.arange(k)[None, :]
    win = a[idx]
    good = ok[idx].all(1)
    win = win[good]
    if not len(win):
        return np.empty(0, np.uint64)
    pw = (np.uint64(4) ** np.arange(k - 1, -1, -1, dtype=np.uint64))
    fwd = (win.astype(np.uint64) * pw).sum(1)
    rc = ((np.uint64(3) - win[:, ::-1].astype(np.uint64)) * pw).sum(1)
    can = np.minimum(fwd, rc)
    # splitmix64 so the low bits used for subsampling are well mixed
    x = can + np.uint64(0x9E3779B97F4A7C15)
    x = ((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9))
    x = ((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB))
    h = x ^ (x >> np.uint64(31))
    h = h[(h % np.uint64(FRAC)) == np.uint64(0)]
    return np.unique(h)


def comp4(seq):
    a = codes(seq)
    ok = a < 4
    n = len(a) - 3
    if n <= 0:
        return np.zeros(256, np.float32)
    idx = np.arange(n)[:, None] + np.arange(4)[None, :]
    win, good = a[idx], ok[idx].all(1)
    win = win[good]
    if not len(win):
        return np.zeros(256, np.float32)
    code = (win.astype(np.int64) * np.array([64, 16, 4, 1])).sum(1)
    v = np.bincount(code, minlength=256).astype(np.float32)
    nrm = np.linalg.norm(v)
    return v / nrm if nrm > 0 else v


# ----------------------------------------------------------------- nearest neighbour
def nn_k21(gi_test, gi_train, hidx, hgene, ntest_k):
    """max shared subsampled 21-mer count of each test gene against any single training gene."""
    is_tr = np.zeros(hgene.max() + 1, bool); is_tr[gi_train] = True
    is_te = np.zeros(hgene.max() + 1, bool); is_te[gi_test] = True
    keep_te, keep_tr = is_te[hgene], is_tr[hgene]
    # group by hash: hidx is sorted, so equal hashes are contiguous
    out = {g: 0 for g in gi_test}
    bnd = np.flatnonzero(np.diff(hidx)) + 1
    starts = np.concatenate([[0], bnd]); ends = np.concatenate([bnd, [len(hidx)]])
    rows, cols, dropped = [], [], 0
    for s, e in zip(starts, ends):
        if e - s > MAXG:
            dropped += 1
            continue
        sl = slice(s, e)
        gt = hgene[sl][keep_te[sl]]
        gr = hgene[sl][keep_tr[sl]]
        if not len(gt) or not len(gr):
            continue
        rows.append(np.repeat(gt, len(gr))); cols.append(np.tile(gr, len(gt)))
    if rows:
        r = np.concatenate(rows); c = np.concatenate(cols)
        M = sparse.coo_matrix((np.ones(len(r), np.int32), (r, c)),
                              shape=(hgene.max() + 1, hgene.max() + 1)).tocsr()
        mx = np.asarray(M.max(axis=1).todense()).ravel()
    else:
        mx = np.zeros(hgene.max() + 1, np.int32)
    return {g: (float(mx[g]) / ntest_k[g] if ntest_k[g] else np.nan) for g in gi_test}, dropped


def nn_k4(gi_test, gi_train, P):
    S = P[gi_test] @ P[gi_train].T
    return dict(zip(gi_test, S.max(1)))


# ----------------------------------------------------------------- metrics
def binmetrics(pred, rate, cov, ybin):
    ed = rate * cov
    G = 100 * ed.sum() / max(cov.sum(), 1e-9)
    k = max(1, int(TOPK * len(pred)))
    top = np.argpartition(-pred, k)[:k]
    M = 100 * ed[top].sum() / max(cov[top].sum(), 1e-9)
    out = {"n": int(len(pred)), "pos_rate": round(float(ybin.mean()), 5),
           "med_cov": round(float(np.median(cov)), 1),
           "global_index": round(float(G), 4),
           "enr_top0.1pct": round(float(M / max(G, 1e-9)), 3)}
    if 0 < ybin.mean() < 1:
        out["auroc"] = round(float(roc_auc_score(ybin, pred)), 4)
        out["auroc_cov"] = round(float(roc_auc_score(ybin, cov)), 4)
        out["margin"] = round(out["auroc"] - out["auroc_cov"], 4)
    return out


def run(name, seqs):
    uni, oofp = UNIS[name]
    metas = sorted(glob.glob(os.path.join(uni, "meta_*.parquet")))
    meta = pd.concat([pd.read_parquet(m, columns=["chrom", "pos", "gene", "cov_t", "rate_t"])
                      for m in metas], ignore_index=True)
    oof = pd.read_parquet(oofp)
    assert len(oof) == len(meta), f"{name}: oofpred {len(oof)} vs meta {len(meta)}"
    assert (oof.pos.values == meta.pos.values).all(), f"{name}: oofpred not in meta row order"
    pred = oof.oof_pred.values.astype(float)
    rate = meta.rate_t.values.astype(float); cov = meta.cov_t.values.astype(float)
    ybin = (rate > 0.01).astype(int)
    genes = meta.gene.astype(str).values
    print(f"\n[{name}] {len(meta):,} sites, {len(set(genes)):,} genes, "
          f"pooled AUROC {roc_auc_score(ybin, pred):.4f}", flush=True)

    # gene index restricted to genes we have a CDS for
    have = np.array([g in seqs for g in genes])
    print(f"  CDS available for {have.mean()*100:.1f}% of positions", flush=True)
    ug = sorted(set(genes[have]))
    gid = {g: i for i, g in enumerate(ug)}
    gcode = np.full(len(genes), -1, np.int64)
    gcode[have] = [gid[g] for g in genes[have]]

    # sketches, once
    print(f"  sketching {len(ug):,} genes ...", flush=True)
    hs = [kmer_hashes(seqs[g]) for g in ug]
    ntest_k = np.array([len(h) for h in hs], np.float64)
    hidx = np.concatenate(hs) if hs else np.empty(0, np.uint64)
    hgene = np.concatenate([np.full(len(h), i, np.int64) for i, h in enumerate(hs)])
    o = np.argsort(hidx, kind="stable"); hidx, hgene = hidx[o], hgene[o]
    P = np.stack([comp4(seqs[g]) for g in ug])
    print(f"  {len(hidx):,} subsampled 21-mers, median {int(np.median(ntest_k))} per gene",
          flush=True)

    sim21, sim4 = {}, {}
    dummy = np.empty((len(meta), 1), np.int8)
    for f, (tr, te) in enumerate(
            StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(dummy, ybin, genes)):
        gtr = np.unique(gcode[tr][gcode[tr] >= 0])
        gte = np.unique(gcode[te][gcode[te] >= 0])
        assert not (set(gtr) & set(gte)), "fold leaks a gene"
        d21, drop = nn_k21(gte, gtr, hidx, hgene, ntest_k)
        sim21.update(d21); sim4.update(nn_k4(gte, gtr, P))
        print(f"  fold{f}: {len(gte):,} test genes vs {len(gtr):,} train genes "
              f"({drop:,} repeat k-mers dropped)", flush=True)

    s21 = np.array([sim21.get(c, np.nan) if c >= 0 else np.nan for c in gcode])
    s4 = np.array([sim4.get(c, np.nan) if c >= 0 else np.nan for c in gcode])

    res = {"construct": name, "sites": int(len(meta)),
           "pooled_auroc": round(float(roc_auc_score(ybin, pred)), 4), "bins": {}}
    gl = pd.DataFrame({"g": gcode, "s21": s21, "s4": s4})[gcode >= 0].drop_duplicates("g")
    res["nn_dist"] = {k: round(float(v), 4) for k, v in
                      zip(["p5", "p25", "p50", "p75", "p95"],
                          np.nanpercentile(gl.s21, [5, 25, 50, 75, 95]))}
    print(f"  nearest-training-gene 21-mer containment, gene percentiles: {res['nn_dist']}",
          flush=True)

    for tag, s in (("k21", s21), ("k4", s4)):
        gs = gl.s21 if tag == "k21" else gl.s4
        edges = np.nanpercentile(gs, np.linspace(0, 100, NBIN + 1))
        edges[0] -= 1e-9; edges[-1] += 1e-9
        rows = []
        for b in range(NBIN):
            m = (s > edges[b]) & (s <= edges[b + 1]) & np.isfinite(s)
            if m.sum() < 5000:
                continue
            r = binmetrics(pred[m], rate[m], cov[m], ybin[m])
            r.update(bin=b + 1, sim_lo=round(float(edges[b]), 4),
                     sim_hi=round(float(edges[b + 1]), 4),
                     n_genes=int(len(np.unique(gcode[m]))))
            rows.append(r)
        res["bins"][tag] = rows
        print(f"\n  --- stratified by {tag} (bin 1 = least similar to training)")
        print(f"  {'bin':>3} {'sim range':>16} {'genes':>7} {'sites':>10} {'pos%':>6} "
              f"{'medcov':>7} {'AUROC':>7} {'cov':>7} {'margin':>7} {'enr@0.1%':>9}")
        for r in rows:
            print(f"  {r['bin']:>3} {r['sim_lo']:>7.3f}-{r['sim_hi']:<8.3f} {r['n_genes']:>7,} "
                  f"{r['n']:>10,} {100*r['pos_rate']:>5.2f} {r['med_cov']:>7.1f} "
                  f"{r.get('auroc', float('nan')):>7.4f} {r.get('auroc_cov', float('nan')):>7.4f} "
                  f"{r.get('margin', float('nan')):>+7.4f} {r['enr_top0.1pct']:>9.2f}")
    return res


def main():
    seqs = read_fa(os.path.join(SP, "cds.fa"))
    print(f"[cds] {len(seqs):,} gene sequences loaded", flush=True)
    out = [run(n, seqs) for n in UNIS]
    json.dump(out, open(os.path.join(SP, "nn_strat.json"), "w"), indent=1)
    print(f"\nWROTE {os.path.join(SP, 'nn_strat.json')}")


if __name__ == "__main__":
    main()
