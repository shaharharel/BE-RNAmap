"""Aggregate position-level predictions into a ranked gene hotspot list.

The deliverable unit of this work is the gene, not the isolated position: a
hotspot is a gene whose coding sequence carries an elevated editing index, which
is how the measured ground truth is defined.

    python analysis/gene_hotspots.py --predictions results/REPAIRv1 \
        --out results/REPAIRv1/gene_hotspots.csv

A gene's predicted susceptibility is the coverage-weighted mean of its
positions' predictions, matching how its measured index is a coverage-weighted
mean of its positions' rates. Ranking genes by their single most extreme
position instead would reward long genes, which have more chances to contain one.

Reported per gene:
    predicted_index     coverage-weighted mean prediction
    observed_index      measured editing index, from reads alone
    n_positions         scored positions in the gene
    coverage            summed treated coverage

Alongside the table, the script reports how well the ranking recovers the most
edited genes, with a coverage-ranked control. Coverage is the confounder that
matters here: a deeply sequenced gene is easier to call edited, so a ranking
that merely rediscovers depth has added nothing.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from berrnamap.panel import editing_index  # noqa: E402


def aggregate(preds: pd.DataFrame) -> pd.DataFrame:
    """Coverage-weighted aggregation of positions to genes."""
    def one(group):
        cov = group.cov_t.to_numpy(float)
        return pd.Series({
            "n_positions": len(group),
            "coverage": cov.sum(),
            "predicted_index": float(np.average(group.pred, weights=cov)),
            "observed_index": editing_index(group.ed_t.to_numpy(float), cov),
        })

    out = preds.groupby("gene", sort=True).apply(one, include_groups=False)
    return out.reset_index().sort_values("predicted_index", ascending=False)


def auroc(score, label) -> float:
    """Rank-based AUROC, with ties handled by average rank."""
    label = np.asarray(label, bool)
    n_pos, n_neg = label.sum(), (~label).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(score).rank().to_numpy()
    return (ranks[label].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def recovery(genes: pd.DataFrame, top_fraction: float = 0.1) -> dict:
    """How well predicted rank recovers the most-edited genes, against coverage."""
    k = max(1, int(round(top_fraction * len(genes))))
    threshold = genes.observed_index.nlargest(k).min()
    is_hotspot = (genes.observed_index >= threshold).to_numpy()
    return {
        "n_genes": len(genes),
        "n_hotspots": int(is_hotspot.sum()),
        "model_auroc": auroc(genes.predicted_index.to_numpy(), is_hotspot),
        "coverage_auroc": auroc(genes.coverage.to_numpy(), is_hotspot),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True, type=Path,
                    help="a results directory, or an oof_predictions.parquet")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--top-fraction", type=float, default=0.1)
    args = ap.parse_args()

    path = args.predictions
    if path.is_dir():
        path = path / "oof_predictions.parquet"
    if not path.exists():
        raise SystemExit(f"no predictions at {path}. Run train/run_oof.py first.")

    preds = pd.read_parquet(path)
    missing = {"gene", "cov_t", "ed_t", "pred"} - set(preds.columns)
    if missing:
        raise SystemExit(f"predictions are missing columns: {sorted(missing)}")

    genes = aggregate(preds)
    out = args.out or path.parent / "gene_hotspots.csv"
    genes.to_csv(out, index=False)

    stats = recovery(genes, args.top_fraction)
    print(f"{len(preds):,} positions -> {stats['n_genes']:,} genes")
    print(f"wrote {out}")
    print(f"\nrecovery of the top {100 * args.top_fraction:.0f}% most edited genes "
          f"({stats['n_hotspots']} genes):")
    print(f"  model AUROC     {stats['model_auroc']:.3f}")
    print(f"  coverage AUROC  {stats['coverage_auroc']:.3f}   <- the floor to beat")
    if np.isfinite(stats["model_auroc"]) and np.isfinite(stats["coverage_auroc"]):
        if stats["model_auroc"] <= stats["coverage_auroc"]:
            print("\n  The model does not beat coverage on this construct. "
                  "Read the ranking as depth, not susceptibility.")

    print("\ntop predicted genes:")
    print(genes.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
