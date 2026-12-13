#!/usr/bin/env python
"""recall at the published list size, model vs every floor vs chance, ONE pipeline.

The manuscript claims a 'share of the published list recovered by taking as many genes as
they report from the genes they measured'. That is recall@N with N = the number of her
hotspots present in the scored universe, which on a size-matched pick equals precision@N.
Everything here comes from the same OOF parquet and the same aggregation code as
recovery_v2.py, so model, floor and chance are strictly comparable.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

OUT = "/private/tmp/claude-501/-Users-shaharharel-Documents-github-edit-deaminase/531923af-b621-4a0e-b835-3f8d5d947a21/scratchpad/external_at_listsize.json"


def recall_at_n(y, s, n):
    order = np.argsort(-np.asarray(s, float), kind="mergesort")
    return float(y[order[:n]].sum()), float(y[order[:n]].sum() / y.sum())


def main():
    ex = C.exon_annotation()
    glen = ex.assign(L=ex.end - ex.start + 1).groupby("gene").L.sum().rename("gene_len")
    res = {"note": "recall at N = n_positives in the scored universe; single pipeline, "
                   "same OOF parquet and aggregation as recovery_v2.py"}

    for editor in ["ABE", "CBE"]:
        cand = C.load_gold(editor, "cand")
        gold_g = C.load_gold(editor, "genes")
        sites = C.load_sites(editor)
        genes = C.aggregate(sites, "gene").merge(glen, left_on="gene", right_index=True,
                                                 how="left")
        genes["unit_len"] = genes["gene_len"].fillna(genes["n_sites"])
        goldset = set(gold_g.gene)
        res[editor] = {"published_list": len(goldset),
                       "her_measured_genes": int(cand.gene.nunique())}

        for uname, sub in [("full", genes),
                           ("candidate", genes[genes.gene.isin(set(cand.gene))])]:
            sub = sub.reset_index(drop=True)
            y = sub.gene.isin(goldset).values.astype(int)
            N = int(y.sum())
            block = {"n_units": int(len(y)), "n_positives": N,
                     "chance_pct": round(100.0 * N / len(y), 1)}
            for name in C.AGGS + list(C.FLOORS) + [C.REFERENCE]:
                col = C.FLOORS.get(name, name)
                if col not in sub.columns:
                    continue
                s = sub[col].values.astype(float)
                s = np.nan_to_num(s, nan=np.nanmedian(s[np.isfinite(s)]))
                hit, rec = recall_at_n(y, s, N)
                block[name] = {"shared": int(hit), "pct": round(100.0 * rec, 1)}
            res[editor][uname] = block

            print(f"\n=== {editor} / {uname}: {len(y)} genes, {N} published hotspots, "
                  f"chance {block['chance_pct']}%")
            for name in ["pred_index", "pred_top5", "pred_top20", "pred_uw_idx",
                         "floor_mean_cov", "floor_total_cov", "floor_n_sites", "floor_len",
                         "obs_index"]:
                if name in block:
                    b = block[name]
                    print(f"    {name:16s} {b['shared']:5d}/{N}  {b['pct']:5.1f}%"
                          f"   ({b['pct'] - block['chance_pct']:+5.1f} vs chance)")

    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
