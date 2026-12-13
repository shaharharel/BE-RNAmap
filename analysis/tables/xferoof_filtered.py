"""xferoof_filtered.py -- recompute Supplementary Table S10 under the germline-filtered policy.

WHY. S10 (tab:xferoof) is the one live table still computed on RAW treated rates: its producer
experiments/phase4_arch/transfer_oof_named.py applies no germline exclusion, while Tables S1, S5,
S6, S11 and S14 all drop rate_t >= 0.9. The discrepancy was confirmed against
manuscript/figures/data/pred_panel_matrix.json, whose per-row ratio to S10 tracks each target
construct's independently measured filtered/raw shift (E59A pair: 1.074 observed vs 1.075 expected).

WHAT CHANGES vs transfer_oof_named.py, and nothing else:
  1. the germline filter (rate_t < 0.9) and the universe coverage floor (cov_t >= 10) are applied
     to every universe before anything is merged or ranked;
  2. one row is added, ABEmax 660112 -> E59A/V106W, the source of the 123% claim in Results 3.1,
     which appears in no current table;
  3. the target's OWN top-0.1% panel enrichment is reported, not just its AUROC. It is the
     denominator of the 123%/137% percentages, so printing it makes them derivable.
  4. argsort is kind="stable", as in tail_ci.py, so tie order at the 0.1% boundary is reproducible.

PREDICTION VECTORS come from the GCS reproduction directory, which holds exactly one vector per
construct, the md5-verified canonical one, with superseded copies archived. That removes the
file-preference ambiguity between the two existing artifacts (transfer_oof_named.py prefers
_canon_oofpred, pred_panel_matrix.py prefers the plain name, and for ABEmax 565401 and BE3 those
were different files).

Read-only: writes one JSON and prints a table. Touches no manuscript file.
"""
from __future__ import annotations
import argparse, glob, json, os, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
KS = (0.001, 0.005, 0.01, 0.05)
HI, MINCOV = 0.9, 10

# construct key -> display name used in the manuscript table
DISP = {
    "PRJNA565401_ABEmax":     "ABEmax 565401",
    "ABEmax_660112":          "ABEmax 660112",
    "PRJNA811343_ABE8e":      "ABE8e 811343",
    "ABE8e_1086170":          "ABE8e 1086170",
    "E59A-V106W_660634":      "ABEmax-E59A/V106W 660634",
    "PRJNA498063":            "BE3 498063",
    "BE4max_660112":          "BE4max 660112",
    "BE4max-A3A_660112":      "BE4max-A3A 660112",
    "miniABEmax-V82G_565401": "miniABEmax-V82G 565401",
}

# (source, target, match label) -- S10's nine rows in printed order, plus the added row
PAIRS = [
    ("PRJNA565401_ABEmax", "ABEmax_660112",          "Same construct"),
    ("PRJNA811343_ABE8e",  "ABE8e_1086170",          "Same construct"),
    ("PRJNA565401_ABEmax", "ABE8e_1086170",          "Same deaminase"),
    ("PRJNA811343_ABE8e",  "ABEmax_660112",          "Same deaminase"),
    ("PRJNA565401_ABEmax", "E59A-V106W_660634",      "Same deaminase"),
    ("ABEmax_660112",      "E59A-V106W_660634",      "Same deaminase"),   # ADDED: the 123% row
    ("PRJNA811343_ABE8e",  "E59A-V106W_660634",      "Same deaminase"),
    ("PRJNA498063",        "BE4max_660112",          "Same deaminase"),
    ("PRJNA498063",        "BE4max-A3A_660112",      "Cross deaminase"),
    ("PRJNA565401_ABEmax", "miniABEmax-V82G_565401", "Parent, one study"),
]

# the published S10 values, for a side-by-side delta only (panel enr, cov enr)
PUB = {
    ("PRJNA565401_ABEmax", "ABEmax_660112"):          (0.7316, 0.6282, 0.7465, 21.9, 1.5),
    ("PRJNA811343_ABE8e",  "ABE8e_1086170"):          (0.7948, 0.5708, 0.7918, 11.8, 1.8),
    ("PRJNA565401_ABEmax", "ABE8e_1086170"):          (0.7351, 0.6125, 0.7832,  5.5, 1.8),
    ("PRJNA811343_ABE8e",  "ABEmax_660112"):          (0.7049, 0.5983, 0.7513, 10.6, 1.5),
    ("PRJNA565401_ABEmax", "E59A-V106W_660634"):      (0.6565, 0.6301, 0.6738, 11.4, 1.0),
    ("PRJNA811343_ABE8e",  "E59A-V106W_660634"):      (0.6095, 0.6137, 0.6744,  6.8, 1.1),
    ("PRJNA498063",        "BE4max_660112"):          (0.8171, 0.6145, 0.8205,  8.6, 1.4),
    ("PRJNA498063",        "BE4max-A3A_660112"):      (0.6386, 0.5309, 0.7719,  0.7, 2.3),
    ("PRJNA565401_ABEmax", "miniABEmax-V82G_565401"): (0.7215, 0.4503, 0.7428,  4.0, 0.6),
}

PRED = {   # the one canonical vector per construct, as named in repro_S1_S5/predictions/
    "PRJNA565401_ABEmax":     "uni_PRJNA565401_ABEmax_attn2L_logmse_canon_oofpred.parquet",
    "PRJNA811343_ABE8e":      "uni_PRJNA811343_ABE8e_attn2L_logmse_canon_oofpred.parquet",
    "ABEmax_660112":          "uni_ABEmax_660112_attn2L_logmse_oofpred.parquet",
    "ABE8e_1086170":          "uni_ABE8e_1086170_attn2L_logmse_oofpred.parquet",
    "E59A-V106W_660634":      "uni_E59A-V106W_660634_attn2L_logmse_oofpred.parquet",
    "PRJNA498063":            "uni_PRJNA498063_attn2L_logmse_oofpred.parquet",
    "BE4max_660112":          "uni_BE4max_660112_attn2L_logmse_oofpred.parquet",
    "BE4max-A3A_660112":      "uni_BE4max-A3A_660112_attn2L_logmse_oofpred.parquet",
    "miniABEmax-V82G_565401": "uni_miniABEmax-V82G_565401_attn2L_logmse_oofpred.parquet",
}


def enrich(pred, rate, cov):
    """Editing-index enrichment inside the top K of the ranking. Matches ablate_mlp.enrich,
    with a stable argsort."""
    ed = rate * cov
    G = 100 * ed.sum() / max(cov.sum(), 1e-9)
    order = np.argsort(-pred, kind="stable")
    n = len(pred)
    rows = []
    for k in KS:
        m = order[:max(1, int(k * n))]
        M = 100 * ed[m].sum() / max(cov[m].sum(), 1e-9)
        rows.append({"K": k * 100, "idx": round(float(M), 4), "enr": round(float(M / max(G, 1e-9)), 3)})
    return round(float(G), 4), rows


def load_universe(meta_root, pred_root, key, raw=False):
    """meta joined to that universe's own OOF prediction, in shard order, germline-filtered.

    The join is positional, so the filter MUST be applied after the prediction column is attached,
    exactly as the shard order defines it."""
    metas = sorted(glob.glob(os.path.join(meta_root, f"uni_{key}", "meta_*.parquet")))
    assert metas, f"no meta shards for {key}"
    meta = pd.concat([pd.read_parquet(m, columns=["chrom", "pos", "cov_t", "rate_t"])
                      for m in metas], ignore_index=True)
    oof = pd.read_parquet(os.path.join(pred_root, PRED[key]))
    assert len(oof) == len(meta), f"{key}: {len(oof)} preds vs {len(meta)} meta rows"
    meta["oof_pred"] = oof.oof_pred.values
    meta["chrom"] = meta["chrom"].astype(str)
    meta["pos"] = meta["pos"].astype(np.int64)
    n0 = len(meta)
    if not raw:
        meta = meta[(meta.cov_t >= MINCOV) & (meta.rate_t < HI)]
    meta = meta.drop_duplicates(["chrom", "pos"])
    print(f"  [{key}] {n0:,} rows -> {len(meta):,} after "
          f"{'no filter, ' if raw else f'germline (<{HI}) + cov>={MINCOV}, '}dedup", flush=True)
    return meta


def run(meta_root, pred_root, raw=False):
    need = sorted({k for p in PAIRS for k in p[:2]})
    uni = {}
    for k in need:
        uni[k] = load_universe(meta_root, pred_root, k, raw=raw)
    out = []
    for src, tgt, match in PAIRS:
        s = uni[src][["chrom", "pos", "oof_pred"]]
        t = uni[tgt]
        j = t.merge(s, on=["chrom", "pos"], how="inner", suffixes=("_t", "_s"))
        pred = j.oof_pred_s.to_numpy(np.float64)
        own = j.oof_pred_t.to_numpy(np.float64)
        rate = j.rate_t.to_numpy(np.float64)
        cov = j.cov_t.to_numpy(np.float64)
        ybin = (rate > 0.01).astype(np.int64)
        G, rows = enrich(pred, rate, cov)
        _, crows = enrich(cov, rate, cov)
        _, orows = enrich(own, rate, cov)
        r = {
            "src": src, "tgt": tgt, "match": match,
            "src_disp": DISP[src], "tgt_disp": DISP[tgt],
            "n": int(len(j)), "frac_of_target": round(len(j) / len(t), 4),
            "global_index": G, "pos_rate": round(float(ybin.mean()), 5),
            "transfer_auroc": round(float(roc_auc_score(ybin, pred)), 4),
            "coverage_auroc": round(float(roc_auc_score(ybin, cov)), 4),
            "own_auroc": round(float(roc_auc_score(ybin, own)), 4),
            "panel_enr": rows[0]["enr"], "cov_enr": crows[0]["enr"], "own_enr": orows[0]["enr"],
            "frac_of_own": round(rows[0]["enr"] / max(orows[0]["enr"], 1e-9), 4),
            "transfer_rows": rows, "coverage_rows": crows, "own_rows": orows,
        }
        out.append(r)
        print(f"  {DISP[src]:<26} -> {DISP[tgt]:<26} n={len(j):>9,}  "
              f"panel {r['panel_enr']:>7.3f}x  own {r['own_enr']:>7.3f}x  "
              f"cov {r['cov_enr']:>6.3f}x  frac_of_own {100*r['frac_of_own']:>6.1f}%", flush=True)
    return out


def report(out, raw=False):
    tag = "RAW (no filter)" if raw else "GERMLINE-FILTERED"
    print(f"\n{'='*132}\n RECOMPUTED TABLE S10, {tag}\n{'='*132}")
    print(f"{'Model trained on':<26}{'Predicted construct':<26}{'Match':<18}{'n':>10}"
          f"{'Xfer':>8}{'Cov':>8}{'Own':>8}{'Panel':>9}{'Own enr':>9}{'Cov enr':>9}{'%own':>8}")
    for r in out:
        print(f"{r['src_disp']:<26}{r['tgt_disp']:<26}{r['match']:<18}{r['n']:>10,}"
              f"{r['transfer_auroc']:>8.4f}{r['coverage_auroc']:>8.4f}{r['own_auroc']:>8.4f}"
              f"{r['panel_enr']:>8.2f}x{r['own_enr']:>8.2f}x{r['cov_enr']:>8.2f}x"
              f"{100*r['frac_of_own']:>7.1f}%")

    print(f"\n{'-'*132}\n DELTA vs THE PUBLISHED S10 (published value -> recomputed)\n{'-'*132}")
    print(f"{'pair':<54}{'Xfer AUROC':>22}{'Cov AUROC':>20}{'Own AUROC':>20}{'Panel enr':>20}{'Cov enr':>18}")
    for r in out:
        k = (r["src"], r["tgt"])
        if k not in PUB:
            print(f"{r['src_disp']+' -> '+r['tgt_disp']:<54}{'(row not in published S10)':>100}")
            continue
        pa, pc, po, pe, pv = PUB[k]
        print(f"{r['src_disp']+' -> '+r['tgt_disp']:<54}"
              f"{f'{pa:.4f} -> {r[chr(39)+chr(39)] if False else r[chr(116)+chr(114)+chr(97)+chr(110)+chr(115)+chr(102)+chr(101)+chr(114)+chr(95)+chr(97)+chr(117)+chr(114)+chr(111)+chr(99)]:.4f}':>22}"
              f"{f'{pc:.4f} -> {r[chr(99)+chr(111)+chr(118)+chr(101)+chr(114)+chr(97)+chr(103)+chr(101)+chr(95)+chr(97)+chr(117)+chr(114)+chr(111)+chr(99)]:.4f}':>20}"
              f"{f'{po:.4f} -> {r[chr(111)+chr(119)+chr(110)+chr(95)+chr(97)+chr(117)+chr(114)+chr(111)+chr(99)]:.4f}':>20}"
              f"{f'{pe:.1f}x -> {r[chr(112)+chr(97)+chr(110)+chr(101)+chr(108)+chr(95)+chr(101)+chr(110)+chr(114)]:.2f}x':>20}"
              f"{f'{pv:.1f}x -> {r[chr(99)+chr(111)+chr(118)+chr(95)+chr(101)+chr(110)+chr(114)]:.2f}x':>18}")

    print(f"\n{'-'*132}\n THE RESULTS 3.1 PERCENTAGES (text says 123% and 137%)\n{'-'*132}")
    for r in out:
        if r["tgt"] == "E59A-V106W_660634":
            print(f"  {r['src_disp']:<26} panel {r['panel_enr']:>7.3f}x / own {r['own_enr']:>7.3f}x"
                  f"  =  {100*r['frac_of_own']:>6.1f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default=os.path.join(HERE, "meta"))
    ap.add_argument("--pred", default=os.path.join(HERE, "pred"))
    ap.add_argument("--raw", action="store_true",
                    help="no germline filter: reproduces the published S10 as a control")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    t0 = time.time()
    out = run(a.meta, a.pred, raw=a.raw)
    report(out, raw=a.raw)
    p = a.out or os.path.join(HERE, "s10_raw.json" if a.raw else "s10_filtered.json")
    json.dump(out, open(p, "w"), indent=1)
    print(f"\nwrote {p}  ({time.time()-t0:.0f}s)")
