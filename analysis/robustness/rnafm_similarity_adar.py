#!/usr/bin/env python
"""rnafm_similarity_adar.py -- the similarity stratification for the three ADAR constructs, streamed from GCS.

WHY THIS IS SEPARATE. The other eleven constructs have complete feature stores on the box. The
three ADAR universes do not, and the disk has only ~6 GB free. But the similarity analysis needs
only meta + the 640-d edited-base block of rnafm + the published out-of-fold prediction: not
contact, not hand. And it touches each rnafm shard exactly once, to accumulate a per-gene sum.
So each ~1 GB shard is fetched, folded into the running sum, and deleted. Peak disk is one shard,
not one universe. (Training is different and genuinely does need the whole store resident, because
it random-accesses rows across folds. That remains blocked on disk.)

Everything else matches rnafm_similarity.py exactly: centered per-gene mean embeddings, max cosine to the
nearest gene in that fold's TRAINING set, canonical StratifiedGroupKFold(5, shuffle, seed 0),
quintiles, coverage-decile matched AUROC with the coverage-only floor, and top-0.1% enrichment.

GUARD. Each construct's pooled AUROC must reproduce its published value (universe_summary_table:
RECODE 0.758, REPAIR 0.7977, RtABE/PRJNA1112529 0.6691) or it is reported as a mismatch, not used.
These three use the FOCAL head, so the oofpred filenames differ from the logmse ones.
"""
from __future__ import annotations
import glob, json, os, subprocess, sys, tempfile, time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

SEED = 0
NBIN, NDEC, MINCELL = 5, 10, 2000
TOPK, DIM = 0.001, 640
OUT = os.environ.get("WORK", os.path.expanduser("~/curve"))
TMP = os.environ.get("ADARTMP", os.path.expanduser("~/adartmp"))
G = os.environ.get("BERNAMAP_SHARD_URI")   # object-store prefix holding the rnafm shards
if not G:
    raise SystemExit("set BERNAMAP_SHARD_URI to the prefix holding the rnafm shards; "
                     "the original run read them from a private bucket")

# name -> (gcs feature dir, gcs oofpred, published pooled AUROC)
C = {
    "RECODE":       (f"{G}/features_v2/uni_RECODE",
                     f"{G}/out/uni_RECODE_attn2L_focal_oofpred.parquet", 0.758),
    "REPAIR":       (f"{G}/features_v2/uni_REPAIR",
                     f"{G}/out/uni_REPAIR_attn2L_focal_oofpred.parquet", 0.7977),
    "PRJNA1112529": (f"{G}/out/uni_PRJNA1112529",
                     f"{G}/out/uni_PRJNA1112529_attn2L_focal_oofpred.parquet", 0.6691),
}


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)


def fetch(src, dst):
    r = sh(f"gsutil -q cp '{src}' '{dst}'")
    if r.returncode != 0:
        raise RuntimeError(f"fetch failed {src}: {r.stderr[:200]}")
    return dst


def load_meta(name, gdir, work):
    """meta parquets are small; fetch them all once."""
    md = os.path.join(work, "meta")
    os.makedirs(md, exist_ok=True)
    if not glob.glob(os.path.join(md, "meta_*.parquet")):
        r = sh(f"gsutil -q -m cp '{gdir}/meta_*.parquet' '{md}/'")
        if r.returncode != 0:
            raise RuntimeError(f"meta fetch failed: {r.stderr[:300]}")
    files = sorted(glob.glob(os.path.join(md, "meta_*.parquet")))
    parts = [pd.read_parquet(f, columns=["chrom", "pos", "gene", "cov_t", "rate_t"])
             for f in files]
    return files, pd.concat(parts, ignore_index=True), [len(p) for p in parts]


def gene_embeddings(name, gdir, metafiles, lens, genes_all, work):
    cache = os.path.join(OUT, f"geneemb_{name}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return list(z["genes"]), z["E"]
    ug = sorted(set(genes_all))
    gid = {g: i for i, g in enumerate(ug)}
    code_all = np.fromiter((gid[g] for g in genes_all), np.int64, len(genes_all))
    S = np.zeros((len(ug), DIM), np.float64)
    Cn = np.zeros(len(ug), np.int64)
    off, t0 = 0, time.time()
    for si, mf in enumerate(metafiles):
        n = lens[si]
        shard = os.path.basename(mf).replace("meta_", "rnafm_").replace(".parquet", ".npy")
        local = os.path.join(work, shard)
        fetch(f"{gdir}/{shard}", local)
        try:
            R = np.load(local, mmap_mode="r")
            assert len(R) == n, f"{shard}: rnafm {len(R)} vs meta {n}"
            code = code_all[off:off + n]
            for i in range(0, n, 200_000):
                blk = np.asarray(R[i:i + 200_000, :DIM]).astype(np.float64)
                np.add.at(S, code[i:i + 200_000], blk)
                np.add.at(Cn, code[i:i + 200_000], 1)
            del R
        finally:
            os.remove(local)                      # peak disk stays at one shard
        off += n
        print(f"    shard {si+1}/{len(metafiles)}  rows {off:,}  ({time.time()-t0:.0f}s)",
              flush=True)
    E = S / np.maximum(Cn, 1)[:, None]
    E = (E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)).astype(np.float32)
    np.savez(cache, genes=np.array(ug, dtype=object), E=E, counts=Cn)
    return ug, E


def run(name):
    gdir, oofg, expect = C[name]
    work = os.path.join(TMP, name)
    os.makedirs(work, exist_ok=True)
    print(f"\n[{name}] fetching meta", flush=True)
    metafiles, meta, lens = load_meta(name, gdir, work)

    oofl = os.path.join(work, "oof.parquet")
    if not os.path.exists(oofl):
        fetch(oofg, oofl)
    oof = pd.read_parquet(oofl)
    if len(oof) != len(meta) or not (oof.pos.values == meta.pos.values).all():
        print(f"[{name}] SKIP: oofpred {len(oof)} vs meta {len(meta)} or row order differs",
              flush=True)
        return None

    pred = oof.oof_pred.values.astype(float)
    rate = meta.rate_t.values.astype(float)
    cov = meta.cov_t.values.astype(float)
    ybin = (rate > 0.01).astype(int)
    if not 0 < ybin.mean() < 1:
        print(f"[{name}] SKIP: degenerate label (pos_rate {ybin.mean():.5f})", flush=True)
        return None
    pooled = float(roc_auc_score(ybin, pred))
    ok = abs(pooled - expect) < 2e-3
    print(f"[{name}] {len(meta):,} sites  pos_rate {ybin.mean():.5f}  pooled AUROC "
          f"{pooled:.4f} vs published {expect} {'OK' if ok else '*** MISMATCH ***'}", flush=True)
    if not ok:
        return {"construct": name, "pooled_auroc": round(pooled, 4), "published": expect,
                "status": "MISMATCH", "bins": []}

    genes = meta.gene.astype(str).values
    ug, E = gene_embeddings(name, gdir, metafiles, lens, genes, work)
    gid = {g: i for i, g in enumerate(ug)}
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
        Gi = 100 * ed[m].sum() / max(cov[m].sum(), 1e-9)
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
                     "enr_top0.1pct": round(float(M / max(Gi, 1e-9)), 3)})
        r = rows[-1]
        print(f"   bin{r['bin']}  cos {r['sim_lo']:.4f}-{r['sim_hi']:.4f}  n {r['n']:>9,}  "
              f"AUROC {r['auroc']:.4f}  matched {r['auroc_covmatched']}  "
              f"floor {r['auroc_cov_floor']}  enr {r['enr_top0.1pct']:.2f}", flush=True)
    return {"construct": name, "pooled_auroc": round(pooled, 4), "published": expect,
            "status": "OK", "bins": rows}


def main():
    os.makedirs(TMP, exist_ok=True)
    out = []
    for n in C:
        try:
            r = run(n)
            if r:
                out.append(r)
        except Exception as e:
            print(f"[{n}] FAILED: {type(e).__name__}: {e}", flush=True)
    p = os.path.join(OUT, "nn_rnafm_adar.json")
    json.dump(out, open(p, "w"), indent=1)
    print(f"\nWROTE {p}  ({sum(r['status']=='OK' for r in out)} OK of {len(out)})")


if __name__ == "__main__":
    main()
