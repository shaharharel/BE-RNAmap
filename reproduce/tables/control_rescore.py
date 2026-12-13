#!/usr/bin/env python3
"""control_rescore.py -- Table 2 control columns (Control index / Control enr. / t/c fold).

Ranks the UNTREATED-control per-position rate/coverage by the SAME DeaminaFormer OOF prediction
(the model never sees control), then reports the control index and treated/control fold at each K%.
This is the "local control-panel rescore" referenced in oof_universe_gated.py; here it is a single
helper that feeds reproduce/tables/assemble.py (retrain mode) via metrics.panel_with_control.

Standard (CBE / ABE) editors only: treated index uses rate_t, control uses rate_c, both on the covered
CDS universe. RtABE/ADAR is special (index = delta = treated - control) and is produced by the ADAR
panel scripts, not here.

Inputs:
  --oofpred   out/uni_<P>_attn2L_logmse_oofpred.parquet   (chrom,pos,oof_pred)
  --treated   treated per-position parquet with chrom,pos,cov_t,rate_t   (uni_<P>/meta_*.parquet glob ok)
  --control   control per-position parquet with chrom,pos,cov_c,rate_c
Output:
  out/uni_<P>_control_panel.json   { global_t, global_c, rows: {K: {sites,idx,ctrl_idx,enr,ctrl_enr,tc}} }
"""
from __future__ import annotations
import argparse, glob, importlib.util, json, os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("metrics", os.path.join(HERE, "metrics.py"))
MM = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(MM)


def _read(glob_or_file, cols):
    fs = sorted(glob.glob(glob_or_file)) if any(c in glob_or_file for c in "*?[") else [glob_or_file]
    return pd.concat([pd.read_parquet(f, columns=cols) for f in fs], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oofpred", required=True)
    ap.add_argument("--treated", required=True)   # chrom,pos,cov_t,rate_t
    ap.add_argument("--control", required=True)   # chrom,pos,cov_c,rate_c
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dp = pd.read_parquet(a.oofpred)                                   # chrom,pos,oof_pred
    tr = _read(a.treated, ["chrom", "pos", "cov_t", "rate_t"])
    ct = _read(a.control, ["chrom", "pos", "cov_c", "rate_c"])
    m = dp.merge(tr, on=["chrom", "pos"], how="inner").merge(ct, on=["chrom", "pos"], how="inner")
    print(f"[control_rescore] joined {len(m):,} positions (oof {len(dp):,} / treated {len(tr):,} / control {len(ct):,})")
    Gt, Gc, rows = MM.panel_with_control(
        m["oof_pred"].values, m["rate_t"].values.astype(float), m["cov_t"].values.astype(float),
        m["rate_c"].values.astype(float), m["cov_c"].values.astype(float), n_universe=len(m))
    json.dump({"global_t": Gt, "global_c": Gc, "rows": rows}, open(a.out, "w"), indent=2)
    print(f"wrote {a.out}  Gt={Gt} Gc={Gc}  @0.1%: idx={rows[0.1]['idx']} ctrl={rows[0.1]['ctrl_idx']} tc={rows[0.1]['tc']}x")


if __name__ == "__main__":
    main()
