#!/usr/bin/env python
"""One site-agreement metric for every pair class, on individually named constructs.

The manuscript currently reports two different quantities. Family generalization uses the
Jaccard overlap of ALL edited positions against a coverage-decile permutation null (TadA
4.1x, ADAR 4.6x, APOBEC 2.0x, cross-deaminase 1.2x), while replication uses the share of
the top-0.1% panel (15 to 52%). They cannot be read on one scale.

Worse, the published TadA and APOBEC values were computed against POOLED arms
(PRJNA660634 perpos_ABEpool, PRJNA603291 perpos_CBEpool), which the rest of the paper has
removed, because a pooled arm sums coverage and edited counts over several constructs.

This recomputes the p3g statistic, unchanged in definition, for named constructs only,
across all three pair classes, so replication, variant and family generalization are
finally on one axis.
"""
import glob, itertools, json, os
import numpy as np
import pandas as pd

# Where the inputs live. The original runs read them from fixed mount points; set
# BERNAMAP_DATA to the directory holding them, or set the per-input variable below.
DATA_ROOT = os.environ.get("BERNAMAP_DATA", os.path.expanduser("~/be-rnamap-data"))


ROOT = os.path.join(DATA_ROOT, "phase4_out")
THR = 0.0            # "edited" = at least one edited read, as in p3g (rate_t > 0)
NPERM = 200
SEED = 0

# universe -> (construct label, deaminase)
UNI = {
    "PRJNA565401_ABEmax": ("ABEmax 565401", "TadA"),
    "ABEmax_660112": ("ABEmax 660112", "TadA"),
    "PRJNA811343_ABE8e": ("ABE8e 811343", "TadA"),
    "ABE8e_1086170": ("ABE8e 1086170", "TadA"),
    "PRJNA811343_ABE9": ("ABE9 811343", "TadA"),
    "ABE9_1086170": ("ABE9 1086170", "TadA"),
    "miniABEmax-V82G_565401": ("miniABEmax-V82G", "TadA"),
    "E59A-V106W_660634": ("ABE8e-E59A/V106W", "TadA"),
    "PRJNA498063": ("BE3 498063", "rat APOBEC1"),
    "BE4max_660112": ("BE4max 660112", "rat APOBEC1"),
    "AncBE4max_660112": ("AncBE4max 660112", "ancestral APOBEC1"),
    "BE4max-A3A_660112": ("BE4max-A3A 660112", "human APOBEC3A"),
}

# (class, source universe, target universe)
PAIRS = [
    ("replication", "PRJNA565401_ABEmax", "ABEmax_660112"),
    ("replication", "PRJNA811343_ABE8e", "ABE8e_1086170"),
    ("replication", "PRJNA811343_ABE9", "ABE9_1086170"),
    ("variant", "PRJNA565401_ABEmax", "PRJNA811343_ABE8e"),
    ("variant", "PRJNA565401_ABEmax", "ABE8e_1086170"),
    ("variant", "PRJNA811343_ABE8e", "ABEmax_660112"),
    ("variant", "PRJNA565401_ABEmax", "miniABEmax-V82G_565401"),
    ("variant", "PRJNA811343_ABE8e", "E59A-V106W_660634"),
    ("variant", "PRJNA498063", "BE4max_660112"),
    ("variant", "PRJNA498063", "AncBE4max_660112"),
    ("cross_deaminase_same_base", "PRJNA498063", "BE4max-A3A_660112"),
    ("cross_deaminase_same_base", "BE4max_660112", "BE4max-A3A_660112"),
    ("cross_base", "PRJNA565401_ABEmax", "PRJNA498063"),
    ("cross_base", "ABEmax_660112", "BE4max_660112"),
]


def decile(x, n=10):
    r = pd.Series(x).rank(method="first")
    return pd.qcut(r, n, labels=False).to_numpy()


def edited(uni):
    fs = sorted(glob.glob(os.path.join(ROOT, f"uni_{uni}", "meta_*.parquet")))
    if not fs:
        return None
    d = pd.concat([pd.read_parquet(f, columns=["chrom", "pos", "cov_t", "rate_t"])
                   for f in fs], ignore_index=True)
    d = d[d.cov_t >= 10].copy()
    d["chrom"] = d.chrom.astype(str)
    d["ed"] = (d.rate_t.values > THR).astype(int)
    return d[["chrom", "pos", "cov_t", "ed"]]


def overlap(dA, dB, label):
    j = dA.merge(dB, on=["chrom", "pos"], suffixes=("_1", "_2"), how="inner")
    if len(j) < 10000:
        return None
    a = j.ed_1.values.astype(bool)
    b = j.ed_2.values.astype(bool)
    inter, union = int((a & b).sum()), int((a | b).sum())
    jac = inter / max(union, 1)
    dec = decile(j.cov_t_2.values, 10)
    rng = np.random.default_rng(SEED)
    null = []
    for _ in range(NPERM):
        bp = b.copy()
        for dd in range(10):
            m = dec == dd
            if m.sum() > 1:
                bp[m] = rng.permutation(bp[m])
        null.append(int((a & bp).sum()) / max(int((a | bp).sum()), 1))
    null = np.array(null)
    return {"pair": label, "n_shared_covered": int(len(j)),
            "n_edited_1": int(a.sum()), "n_edited_2": int(b.sum()), "n_both": inter,
            "jaccard": round(jac, 5), "null_mean": round(float(null.mean()), 5),
            "ratio_vs_cov_null": round(jac / max(null.mean(), 1e-9), 2),
            "z_vs_cov_null": round(float((jac - null.mean()) / max(null.std(), 1e-12)), 1),
            "frac_of_1_also_in_2": round(inter / max(int(a.sum()), 1), 4),
            "frac_of_2_also_in_1": round(inter / max(int(b.sum()), 1), 4)}


cache, res = {}, []
for kind, s, t in PAIRS:
    for u in (s, t):
        if u not in cache:
            cache[u] = edited(u)
            print(f"[load] {u}: {'missing' if cache[u] is None else format(len(cache[u]), ',')}",
                  flush=True)
    if cache[s] is None or cache[t] is None:
        continue
    lab = f"{UNI[s][0]} vs {UNI[t][0]}"
    r = overlap(cache[s], cache[t], lab)
    if r is None:
        print(f"SKIP {lab}: too few shared positions", flush=True)
        continue
    r.update(kind=kind, deaminase_1=UNI[s][1], deaminase_2=UNI[t][1])
    res.append(r)
    print(f"{kind:26s} {lab:42s} jac {r['jaccard']:.4f} null {r['null_mean']:.4f} "
          f"ratio {r['ratio_vs_cov_null']:.2f}x  shared {r['n_shared_covered']:,}", flush=True)

json.dump(res, open(_OUT := os.path.join(DATA_ROOT, "xfer", "site_jaccard_pairs.json"), "w"), indent=1)
print("WROTE", _OUT)
