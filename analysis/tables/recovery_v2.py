#!/usr/bin/env python
"""recovery_v2.py -- gene- and exon-level recovery of the published hotspot lists, with
every candidate aggregation and every floor reported side by side.

Question 1 of the deliverable. Three things this adds over the earlier phase7 run:

  * the aggregation is CHOSEN, not assumed: nine aggregations of the per-position
    prediction are scored together (mean, max, top-k means, coverage-weighted predicted
    index, coverage-free predicted index, counts and fractions of high-propensity bases).
  * FOUR floors, not one: mean coverage (expression), total coverage (burden), number of
    covered target bases, and unit length. The strongest floor per cell is named, and the
    model is compared against THAT one, not against a convenient weak one.
  * precision@k beside AUROC, plus a coverage-matched AUROC, because at exon level the
    prevalence is under 1% and AUROC flatters.

Two label universes are scored at gene level:
  full        every gene in our OOF universe (negatives include genes she never measured)
  candidate   only genes present in S3/S4 (negatives are genes demonstrably edited but
              not called hotspots; the harder and more meaningful framing)
and, as a secondary target, the activity-normalised restatement of her call from
gt_definition_audit.py, size-matched to the published list.

All model scores are held-out-gene 5-fold OOF.

Output: experiments/phase10_deliverable/out/recovery_v2.json
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
MINC = 20
MIN_EXON_SITES = 5


def relative_axis_set(cand: pd.DataFrame, n_target: int) -> tuple:
    """The activity-normalised, size-matched restatement (see gt_definition_audit.py)."""
    x = cand.copy()
    x["pct"] = x.groupby("srr")["index"].rank(pct=True)
    best = None
    for q in np.unique(np.quantile(x["pct"].values, np.linspace(0.0, 0.9995, 240))):
        cnt = x[x["pct"] >= q].groupby("gene").size()
        s = set(cnt[cnt >= MINC].index)
        d = abs(len(s) - n_target)
        if best is None or d < best[0]:
            best = (d, float(q), s)
    return best[2], {"percentile_thresh": round(best[1], 4), "n": len(best[2])}


def score_block(df: pd.DataFrame, y: np.ndarray, label: str) -> dict:
    """Score every aggregation and every floor on one (unit, label) pair."""
    cov = df["log_mean_cov"].values
    rows = {}
    for name in C.AGGS + list(C.FLOORS) + [C.REFERENCE]:
        col = C.FLOORS.get(name, name)
        if col not in df.columns:
            continue
        s = df[col].values.astype(float)
        if not np.isfinite(s).all():
            s = np.nan_to_num(s, nan=np.nanmedian(s[np.isfinite(s)]))
        a = C.boot_auroc(y, s)
        rows[name] = {
            "auroc": a[0], "ci95": [a[1], a[2]],
            "within_cov_decile_auroc": C.within_strata_auroc(y, s, cov),
            **C.enrichment(y, s),
            **C.coverage_matched_enrichment(y, s, cov),
            "kind": ("floor" if name in C.FLOORS else
                     "reference" if name == C.REFERENCE else "model"),
        }
    # the strongest floor, and the model-minus-that-floor paired difference
    floors = {k: v["auroc"] for k, v in rows.items() if v["kind"] == "floor"}
    best_floor = max(floors, key=floors.get)
    bf = df[C.FLOORS[best_floor]].values.astype(float)
    for name in C.AGGS:
        if name not in rows:
            continue
        d = C.paired_delta(y, df[name].values.astype(float), bf)
        rows[name]["minus_best_floor"] = d[0]
        rows[name]["minus_best_floor_ci95"] = [d[1], d[2]]
    best_model = max((k for k in C.AGGS if k in rows), key=lambda k: rows[k]["auroc"])
    return {
        "label": label, "n_units": int(len(y)), "n_positives": int(y.sum()),
        "prevalence": round(float(y.mean()), 5),
        "best_floor": best_floor, "best_floor_auroc": floors[best_floor],
        "best_aggregation": best_model, "best_aggregation_auroc": rows[best_model]["auroc"],
        "model_beats_best_floor": bool(rows[best_model]["auroc"] > floors[best_floor]),
        "scores": rows,
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    ex = C.exon_annotation()
    glen = ex.assign(L=ex.end - ex.start + 1).groupby("gene").L.sum().rename("gene_len")
    out = {"min_exon_sites": MIN_EXON_SITES, "mincount": MINC,
           "note": "all model scores are held-out-gene 5-fold OOF"}

    for editor in ["ABE", "CBE"]:
        print(f"\n{'='*78}\n{editor}\n{'='*78}")
        cand = C.load_gold(editor, "cand")
        gold_g = C.load_gold(editor, "genes")
        gold_e = C.load_gold(editor, "exons")
        sites = C.load_sites(editor)
        print(f"  {len(sites):,} OOF positions, {sites.gene.nunique():,} genes")

        # ---------------- gene level
        genes = C.aggregate(sites, "gene").merge(glen, left_on="gene", right_index=True,
                                                 how="left")
        genes["unit_len"] = genes["gene_len"].fillna(genes["n_sites"])
        res_g = {}
        goldset = set(gold_g.gene)
        res_g["join_quality"] = {
            "gold_genes": len(goldset),
            "gold_in_our_universe": int(len(goldset & set(genes.gene))),
            "frac_gold_joinable": round(len(goldset & set(genes.gene)) / len(goldset), 4),
            "our_genes": int(len(genes)),
            "her_measured_genes": int(cand.gene.nunique()),
        }
        print(f"  gene join: {res_g['join_quality']['frac_gold_joinable']:.3f} of gold genes "
              f"are in our universe")

        for uname, sub in [("full", genes),
                           ("candidate", genes[genes.gene.isin(set(cand.gene))])]:
            sub = sub.reset_index(drop=True)
            y = sub.gene.isin(goldset).values.astype(int)
            b = score_block(sub, y, f"published_genes/{uname}")
            res_g[f"published/{uname}"] = b
            print(f"  [{uname:9s}] n={b['n_units']:6d} pos={b['n_positives']:5d} "
                  f"best agg {b['best_aggregation']:12s} {b['best_aggregation_auroc']:.3f} | "
                  f"best floor {b['best_floor']:16s} {b['best_floor_auroc']:.3f} | "
                  f"beats floor: {b['model_beats_best_floor']}")

        # secondary target: the activity-normalised restatement, size-matched
        rel_set, rel_meta = relative_axis_set(cand, len(gold_g))
        sub = genes[genes.gene.isin(set(cand.gene))].reset_index(drop=True)
        y = sub.gene.isin(rel_set).values.astype(int)
        b = score_block(sub, y, "activity_normalised_genes/candidate")
        res_g["activity_normalised/candidate"] = {**b, "definition": rel_meta}
        print(f"  [rel-axis ] n={b['n_units']:6d} pos={b['n_positives']:5d} "
              f"best agg {b['best_aggregation']:12s} {b['best_aggregation_auroc']:.3f} | "
              f"best floor {b['best_floor']:16s} {b['best_floor_auroc']:.3f} | "
              f"beats floor: {b['model_beats_best_floor']}")

        # ---------------- exon level
        j = C.join_exons(sites, ex)
        print(f"  exon join: {len(j):,}/{len(sites):,} positions "
              f"({100*len(j)/len(sites):.1f}%) in a canonical coding exon")
        exons = C.aggregate(j, "exon_id")
        exons = exons.merge(ex[["exon_id", "gene", "chrom", "start", "end"]], on="exon_id")
        exons["unit_len"] = exons["end"] - exons["start"] + 1
        exons = exons[exons.n_sites >= MIN_EXON_SITES].reset_index(drop=True)
        key = lambda d: d.gene.astype(str) + "|" + d.chrom.astype(str) + ":" + \
            d.start.astype(int).astype(str) + "-" + d.end.astype(int).astype(str)
        exons["ekey"] = key(exons)
        gold_e = gold_e.copy()
        gold_e["ekey"] = key(gold_e)
        ekeys = set(gold_e.ekey)
        res_e = {"join_quality": {
            "gold_exons": int(len(gold_e)),
            "gold_matched_exactly": int(len(ekeys & set(exons.ekey))),
            "frac_gold_joinable": round(len(ekeys & set(exons.ekey)) / len(gold_e), 4),
            "scored_exons": int(len(exons)),
            "min_sites_per_exon": MIN_EXON_SITES}}
        print(f"  exon gold: {res_e['join_quality']['gold_matched_exactly']}/"
              f"{len(gold_e)} matched exactly "
              f"({res_e['join_quality']['frac_gold_joinable']:.3f})")

        for uname, sub in [("full", exons),
                           ("candidate_host", exons[exons.gene.isin(set(cand.gene))])]:
            sub = sub.reset_index(drop=True)
            y = sub.ekey.isin(ekeys).values.astype(int)
            if y.sum() < 30:
                res_e[f"published/{uname}"] = {"status": f"only {int(y.sum())} positives"}
                continue
            b = score_block(sub, y, f"published_exons/{uname}")
            res_e[f"published/{uname}"] = b
            print(f"  [{uname:14s}] n={b['n_units']:7d} pos={b['n_positives']:5d} "
                  f"prev={b['prevalence']:.4f} best agg {b['best_aggregation']:12s} "
                  f"{b['best_aggregation_auroc']:.3f} | best floor {b['best_floor']:16s} "
                  f"{b['best_floor_auroc']:.3f} | beats floor: {b['model_beats_best_floor']}")

        out[editor] = {"gene": res_g, "exon": res_e}

    with open(os.path.join(OUT, "recovery_v2.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(f"\nwrote {OUT}/recovery_v2.json")


if __name__ == "__main__":
    main()
