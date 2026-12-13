"""transfer_oof_named.py -- cross-construct transfer by the published method, on NAMED constructs.

WHY THIS EXISTS, AND WHY transfer_disjoint.py IS NOT ENOUGH.

The site-disjoint test is the strictly stronger evaluation, but it is IMPOSSIBLE for a target whose
universe was built by feature reuse. Such a universe is by construction the intersection of that
editor's covered positions with the donor's feature store, so every one of its positions is also a
donor position: scoring ABEmax (PRJNA565401) against ABE8e (PRJNA1086170) leaves 0 of 4,692,289
positions disjoint. That is not a bug in either analysis; it is what reuse means. Site-disjoint
transfer is therefore available only between independently featurised universes (PRJNA565401,
PRJNA498063, PRJNA811343), and those pairs are run separately.

For the reuse-built constructs the correct test is the one the manuscript already uses, applied to
the right pairs. Each position is scored by the SOURCE study's held-out-gene out-of-fold prediction,
so the model that produced it never trained on that position's gene, and that prediction is then
evaluated against the TARGET construct's independently measured editing. This is leak-free by fold.
What it is not is positionally disjoint, and we say so rather than implying otherwise.

The defect this fixes is construct identity. The published pairs score ABEmax against PRJNA660634,
a pool that CONTAINS ABEmax, and BE3 against PRJNA603291, a pool that contains BE3, so both measure
reproducibility. Every target here is a separately processed, individually named arm that does not
contain the source construct.

Reported per pair: transfer AUROC, the coverage-only AUROC floor on the identical positions, the
target's own in-distribution OOF AUROC as a ceiling, and the transferred panel enrichment with the
coverage-only panel beside it. An AUROC without its floor is not interpretable.

Usage:
  python transfer_oof_named.py --src PRJNA565401_ABEmax --tgt ABE8e_1086170 ABE9_1086170 \
      --root <store> --out <dir>
"""
from __future__ import annotations
import argparse, glob, json, os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# Where the inputs live. The original runs read them from fixed mount points; set
# BERNAMAP_DATA to the directory holding them, or set the per-input variable below.
DATA_ROOT = os.environ.get("BERNAMAP_DATA", os.path.expanduser("~/be-rnamap-data"))


KS = (0.001, 0.005, 0.01, 0.05)


def enrich(pred, rate, cov):
    ed = rate * cov
    G = 100 * ed.sum() / max(cov.sum(), 1e-9)
    order = np.argsort(-pred)
    n = len(pred)
    rows = []
    for k in KS:
        m = order[:max(1, int(k * n))]
        M = 100 * ed[m].sum() / max(cov[m].sum(), 1e-9)
        rows.append({"K": k * 100, "idx": round(float(M), 3), "enr": round(float(M / max(G, 1e-9)), 3)})
    return round(float(G), 4), rows


def load_universe(root, uni):
    """meta (chrom,pos,cov_t,rate_t) joined to that universe's own OOF prediction, in shard order."""
    metas = sorted(glob.glob(os.path.join(root, f"uni_{uni}", "meta_*.parquet")))
    if not metas:
        raise SystemExit(f"no meta shards for {uni} under {root}")
    meta = pd.concat([pd.read_parquet(m, columns=["chrom", "pos", "cov_t", "rate_t"]) for m in metas],
                     ignore_index=True)
    oofp = None
    for cand in (f"uni_{uni}_attn2L_logmse_canon_oofpred.parquet",
                 f"uni_{uni}_attn2L_logmse_oofpred.parquet"):
        if os.path.exists(os.path.join(root, cand)):
            oofp = os.path.join(root, cand)
            break
    if oofp is None:
        raise SystemExit(f"no OOF prediction parquet for {uni}")
    oof = pd.read_parquet(oofp)
    assert len(oof) == len(meta), f"{uni}: {len(oof)} preds vs {len(meta)} meta rows"
    meta["oof_pred"] = oof.oof_pred.values
    meta["chrom"] = meta["chrom"].astype(str)
    meta["pos"] = meta["pos"].astype(np.int64)
    return meta.drop_duplicates(["chrom", "pos"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--tgt", required=True, nargs="+")
    ap.add_argument("--root", default=os.path.join(DATA_ROOT, "phase4_out"))
    ap.add_argument("--out", default=os.path.join(DATA_ROOT, "xfer"))
    a = ap.parse_args()

    src = load_universe(a.root, a.src)[["chrom", "pos", "oof_pred"]]
    print(f"[src {a.src}] {len(src):,} positions with gene-held-out OOF predictions", flush=True)
    res = {"source": a.src, "eval": "co-covered, gene-out-of-fold (source OOF preds vs target labels)",
           "targets": {}}
    for t in a.tgt:
        tg = load_universe(a.root, t)
        j = tg.merge(src, on=["chrom", "pos"], how="inner", suffixes=("_t", "_s"))
        if len(j) < 20000:
            res["targets"][t] = {"status": "too_few_shared", "n": int(len(j))}
            print(f"[tgt {t}] only {len(j):,} shared positions, skipped", flush=True)
            continue
        pred = j.oof_pred_s.to_numpy(np.float64)      # SOURCE model's prediction
        own = j.oof_pred_t.to_numpy(np.float64)       # TARGET's own OOF, the ceiling
        rate = j.rate_t.to_numpy(np.float64)
        cov = j.cov_t.to_numpy(np.float64)
        ybin = (rate > 0.01).astype(np.int64)
        G, rows = enrich(pred, rate, cov)
        _, crows = enrich(cov, rate, cov)
        _, orows = enrich(own, rate, cov)
        out = {"status": "ok", "n_shared": int(len(j)),
               "frac_of_target": round(len(j) / len(tg), 4),
               "global_index": G, "pos_rate": round(float(ybin.mean()), 5),
               "transfer_auroc": round(float(roc_auc_score(ybin, pred)), 4),
               "coverage_floor_auroc": round(float(roc_auc_score(ybin, cov)), 4),
               "own_oof_ceiling_auroc": round(float(roc_auc_score(ybin, own)), 4),
               "transfer_rows": rows, "coverage_rows": crows, "own_rows": orows}
        res["targets"][t] = out
        print(f"[tgt {t}] n={len(j):,} ({out['frac_of_target']:.0%} of target)  "
              f"transfer AUROC {out['transfer_auroc']} "
              f"[floor {out['coverage_floor_auroc']}, ceiling {out['own_oof_ceiling_auroc']}]  "
              f"top-0.1% {rows[0]['enr']}x [coverage {crows[0]['enr']}x, own {orows[0]['enr']}x]",
              flush=True)
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(a.out, f"xferoof_{a.src}.json")
    json.dump(res, open(p, "w"), indent=1)
    print(f"[done] -> {p}", flush=True)


if __name__ == "__main__":
    main()
