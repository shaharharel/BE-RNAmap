"""harness_check.py -- does RNAOffScan reproduce its published accuracy under our loading?

Their test split is a random partition of pooled windows and is not published, so it cannot be
rerun. What can be rebuilt is their LABEL DEFINITION, on our data:

  positive : a C-to-T call in the CBE-treated arm
  negative : a C-to-T call in the matched untreated arm
  a position meeting both is kept only as a negative, as their deduplication does

then balanced to equal classes, scored with their argmax decision (margin > 0 is LABEL_1) and
summarised with macro accuracy, precision, recall and F1, exactly as benchmarking/validation.py
in their repo computes them.

Their reported SNL test figures are accuracy 0.726, precision 0.729, recall 0.726, F1 0.725, and
STL 0.803 / 0.729 / 0.672 / 0.690 on an imbalanced test set. If our loading, label indexing or
window orientation were wrong, a rebuilt label would land at chance.

The call threshold is ours, not theirs: they ran a variant caller, we have per-position rates, so
a position counts as called when its arm's rate exceeds THR at coverage >= 10. The check is run
across three thresholds to show the verdict does not hinge on that choice.
"""
from __future__ import annotations
import os, sys
import numpy as np, pandas as pd, torch
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             matthews_corrcoef, roc_auc_score)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score_rnaoffscan as S

# Inputs live outside the repository; see this directory's README for the
# GCS paths and the expected layout. Point RNAOFFSCAN_DATA at the directory
# holding win_<construct>.parquet and control/perpos_<construct>.parquet.
DATA = os.environ.get("RNAOFFSCAN_DATA", HERE)
CTRL = os.path.join(DATA, "control")
CASES = {
    "BE4max_660112": os.path.join(CTRL, "perpos_BE4max_660112.parquet"),
    "BE4max-A3A_660112": os.path.join(CTRL, "perpos_BE4max-A3A_660112.parquet"),
    "BE3_498063": os.path.join(CTRL, "perpos_BE3_assent.parquet"),
}
THRS = (0.01, 0.02, 0.05)
MINCOV, HI, SEED, NMAX = 10, 0.9, 0, 12000


def build(case, ctrl_path, thr, rng):
    w = pd.read_parquet(os.path.join(DATA, f"win_{case}.parquet"),
                        columns=["chrom", "pos", "cov_t", "rate_t", "win_base"])
    c = pd.read_parquet(ctrl_path, columns=["chrom", "pos", "cov_c", "rate_c"])
    d = w.merge(c.drop_duplicates(["chrom", "pos"]), on=["chrom", "pos"], how="inner")
    d = d[(d.cov_t >= MINCOV) & (d.cov_c >= MINCOV) & (d.rate_t < HI) & (d.rate_c < HI)]
    d = d.drop_duplicates(["chrom", "pos"])
    neg = d[d.rate_c > thr]
    pos = d[(d.rate_t > thr) & ~d.index.isin(neg.index)]   # overlap kept as negative only
    n = min(len(pos), len(neg), NMAX)
    if n < 200:
        return None, len(pos), len(neg)
    pos = pos.sample(n=n, random_state=rng)
    neg = neg.sample(n=n, random_state=rng)
    out = pd.concat([pos.assign(y=1), neg.assign(y=0)], ignore_index=True)
    return out, len(d[(d.rate_t > thr)]), len(neg)


def run(model_key, seqs, dev):
    tok, mod = S.load(model_key, dev)
    return S.score(seqs, tok, mod, dev, bs=256, log_every=0)


if __name__ == "__main__":
    dev = S.pick_device("auto")
    print(f"device {dev}\n")
    cache = {}
    for case, ctrl in CASES.items():
        for thr in THRS:
            d, npos, nneg = build(case, ctrl, thr, SEED)
            if d is None:
                print(f"{case} thr {thr}: too few sites (pos {npos}, neg {nneg})")
                continue
            key = (case, thr)
            print(f"=== {case}  call threshold {100*thr:g}%  "
                  f"{len(d)//2:,} positives + {len(d)//2:,} negatives "
                  f"(pool: {npos:,} treated calls, {nneg:,} control calls)")
            for mk in ("v2", "v1"):
                if mk not in cache:
                    cache[mk] = S.load(mk, dev)
                    # triton 3.x removed tl.dot(trans_b=...), so DNABERT-2's bundled
                    # flash kernel will not compile here. Fall back to the model's own
                    # PyTorch attention path, which it selects when triton is absent.
                    for _n, _m in list(sys.modules.items()):
                        if "DNABERT-2-117M" in _n and hasattr(_m, "flash_attn_qkvpacked_func"):
                            _m.flash_attn_qkvpacked_func = None
                tok, mod = cache[mk]
                m = S.score(d.win_base.tolist(), tok, mod, dev, bs=256, log_every=0)
                yhat = (m > 0).astype(int)
                y = d.y.values
                print(f"  RNAOffScan {mk}: acc {accuracy_score(y, yhat):.3f}  "
                      f"prec {precision_score(y, yhat, average='macro', zero_division=0):.3f}  "
                      f"rec {recall_score(y, yhat, average='macro', zero_division=0):.3f}  "
                      f"F1 {f1_score(y, yhat, average='macro', zero_division=0):.3f}  "
                      f"MCC {matthews_corrcoef(y, yhat):+.3f}  "
                      f"AUROC {roc_auc_score(y, m):.3f}")
            print()
