#!/usr/bin/env python3
"""run_control_rescore.py -- reproduce Table 2 control columns for ABE + CBE from the committed
per-site OOF predictions and the per-position treated+control parquets (all in reproduce/_data,
recovered from GCS). Emits out/uni_<P>_control_panel.json consumed by assemble.py.

We pick the OOF ranking column that reproduces the committed TREATED panel enrichment, then trust the
control columns computed under that same ranking. Treated targets: ABE enr@0.1%=37.59x, CBE=9.46x.
"""
from __future__ import annotations
import importlib.util, json, os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "_data"))
OUTP = os.path.normpath(os.path.join(HERE, "..", "..", "experiments", "phase4_arch", "out"))
_spec = importlib.util.spec_from_file_location("metrics", os.path.join(HERE, "metrics.py"))
MM = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(MM)

# editor -> (persite_oof file, candidate pred columns, perpos file, PRJNA code, target treated enr@0.1%)
JOBS = {
    "ABE": ("abe_persite_oof.parquet", ["pred_prob", "pred_rate"], "perpos_ABEmax_v2snp.parquet",
            "PRJNA565401_ABEmax", 37.59),
    "CBE": ("cbe_persite_oof.parquet", ["pred"], "perpos_BE3_v2snp.parquet",
            "PRJNA498063", 9.46),
}


def main():
    for ed, (oof_f, cands, perpos_f, P, tgt) in JOBS.items():
        oof = pd.read_parquet(os.path.join(DATA, oof_f))
        pp = pd.read_parquet(os.path.join(DATA, perpos_f),
                             columns=["chrom", "pos", "cov_t", "rate_t", "cov_c", "rate_c"])
        best = None
        for col in cands:
            d = oof[["chrom", "pos", col]].rename(columns={col: "oof_pred"})
            m = d.merge(pp, on=["chrom", "pos"], how="inner")
            Gt, Gc, rows = MM.panel_with_control(
                m["oof_pred"].values, m["rate_t"].values.astype(float), m["cov_t"].values.astype(float),
                m["rate_c"].values.astype(float), m["cov_c"].values.astype(float), n_universe=len(m))
            enr = rows[0.1]["enr"]
            print(f"[{ed}] col={col:9s} joined={len(m):,}  treated enr@0.1%={enr:.2f} (target {tgt})  "
                  f"ctrl_enr@0.1%={rows[0.1]['ctrl_enr']:.2f}  tc={rows[0.1]['tc']:.0f}x")
            if best is None or abs(enr - tgt) < abs(best[1] - tgt):
                best = (col, enr, Gt, Gc, rows)
        col, enr, Gt, Gc, rows = best
        ok = abs(enr - tgt) / tgt < 0.02
        out = os.path.join(OUTP, f"uni_{P}_control_panel.json")
        json.dump({"global_t": Gt, "global_c": Gc, "ranking_col": col, "rows": rows},
                  open(out, "w"), indent=2)
        print(f"[{ed}] -> {out}  ranking_col={col}  treated-match={'OK' if ok else 'OFF'}\n")


if __name__ == "__main__":
    main()
