#!/usr/bin/env python3
"""validate_labels.py -- confirm that labels RE-DERIVED from raw (stage_raw.sh) match the frozen
committed per-site labels within tolerance. This closes the provenance loop: it proves the raw->labels
leg reproduces the editing rates the models were trained on (not just that the JSONs match the paper).

Compares, per editor, the recovered per-position (cov_t, rate_t) against the committed
<ed>_persite_oof.parquet on GCS (or a local copy), joined on (chrom,pos).

Metrics (over sites covered in both, cov>=min-cov):
  - n joined / n recovered / n frozen
  - Pearson & Spearman of rate_t (rank agreement is what the panel depends on)
  - median |Δrate|, fraction of sites within 0.5 percentage points
  - global editing index (frozen vs recovered) -- must match within ~2% rel

Usage:
  python reproduce/lib/validate_labels.py --recovered /tmp/cbe_persite_recovered.parquet \
      --frozen <uri-or-path>/PRJNA498063/cbe_persite_oof.parquet --editor CBE
"""
from __future__ import annotations
import argparse, os, subprocess, sys, tempfile
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def _fetch(p):
    if p.startswith("gs://"):
        d = tempfile.mkdtemp(); dst = os.path.join(d, os.path.basename(p))
        subprocess.run(f"gsutil -q cp '{p}' '{dst}'", shell=True, check=True)
        return dst
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recovered", required=True)
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--editor", default="?")
    ap.add_argument("--min-cov", type=int, default=10)
    ap.add_argument("--rate-tol", type=float, default=0.02, help="rel tol on global index")
    a = ap.parse_args()

    rec = pd.read_parquet(_fetch(a.recovered))
    frz = pd.read_parquet(_fetch(a.frozen))
    for d in (rec, frz):
        d.columns = [c.lower() for c in d.columns]
    key = ["chrom", "pos"]
    m = rec[key + ["cov_t", "rate_t"]].merge(frz[key + ["cov_t", "rate_t"]], on=key, suffixes=("_r", "_f"))
    m = m[(m.cov_t_r >= a.min_cov) & (m.cov_t_f >= a.min_cov)]
    if len(m) < 100:
        print(f"[{a.editor}] FAIL: only {len(m)} joined covered sites"); sys.exit(1)

    idx_f = 100 * (m.rate_t_f * m.cov_t_f).sum() / m.cov_t_f.sum()
    idx_r = 100 * (m.rate_t_r * m.cov_t_r).sum() / m.cov_t_r.sum()
    pr = pearsonr(m.rate_t_r, m.rate_t_f)[0]
    sr = spearmanr(m.rate_t_r, m.rate_t_f).correlation
    dabs = np.abs(m.rate_t_r - m.rate_t_f)
    within = float((dabs <= 0.005).mean())
    idx_ok = abs(idx_r - idx_f) <= a.rate_tol * idx_f
    print(f"[{a.editor}] joined {len(m):,} sites (rec {len(rec):,} / frozen {len(frz):,})")
    print(f"  global index  frozen {idx_f:.4f}%  recovered {idx_r:.4f}%  ->  {'OK' if idx_ok else 'GAP'} (tol {a.rate_tol:.0%})")
    print(f"  rate_t  Pearson {pr:.3f}  Spearman {sr:.3f}  median|Δ| {dabs.median()*100:.3f}pp  within0.5pp {within:.1%}")
    ok = idx_ok and sr >= 0.9
    print(f"[{a.editor}] {'PASS' if ok else 'FAIL'} (raw-derived labels {'reproduce' if ok else 'DIVERGE from'} the frozen labels)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
