"""Stage 4: pool runs into per-construct treated and control labels.

For one construct, the treated runs are summed position by position and the
control runs are summed separately, giving coverage and edited-read counts for
each arm. Summing counts rather than averaging per-run rates is what makes the
result an editing index: a deeply sequenced run contributes in proportion to its
depth.

    python pipeline/04_aggregate.py --project PRJNA414340 --construct REPAIRv1 \
        --positions-dir data/positions --out data/labels/REPAIRv1.parquet

Output columns:
    gene, exon_idx, chrom, pos, strand, ref   position identity
    cov_t, ed_t, rate_t                       treated arm
    cov_c, ed_c, rate_c                       control arm
    delta                                     rate_t - rate_c, clipped at zero

``delta`` is the editor-attributable signal and is what ADAR models are trained
on, because endogenous A-to-I editing contributes to rate_t on its own. For TadA
and APOBEC constructs the models are trained on rate_t directly.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from berrnamap.datasets import load_sample_sheet  # noqa: E402

log = logging.getLogger("aggregate")

KEYS = ["gene", "exon_idx", "chrom", "pos", "strand", "ref"]


def pool(paths, arm):
    """Sum coverage and edited counts across runs, position by position."""
    frames = []
    for path in paths:
        if not path.exists():
            raise SystemExit(f"missing per-position file: {path}. Run stage 3 first.")
        frames.append(pd.read_parquet(path, columns=KEYS + ["cov", "edited"]))
    if not frames:
        raise SystemExit(f"no {arm} runs to pool")
    combined = pd.concat(frames, ignore_index=True)
    out = combined.groupby(KEYS, as_index=False).agg(cov=("cov", "sum"),
                                                     edited=("edited", "sum"))
    log.info("  %s: %d runs, %d positions", arm, len(frames), len(out))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--construct", required=True)
    ap.add_argument("--positions-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--min-cov", type=int, default=10,
                    help="minimum treated coverage to keep a position (default 10)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    sheet = load_sample_sheet(args.project)
    sel = sheet[sheet.construct == args.construct]
    if sel.empty:
        raise SystemExit(f"{args.construct!r} is not in {args.project}; have "
                         f"{', '.join(sorted(sheet.construct.unique()))}")

    pos_dir = args.positions_dir / args.project
    log.info("%s / %s", args.project, args.construct)
    treated = pool([pos_dir / f"{r}.parquet"
                    for r in sel[sel.condition == "treated"].run_accession], "treated")
    control = pool([pos_dir / f"{r}.parquet"
                    for r in sel[sel.condition == "control"].run_accession], "control")

    merged = treated.merge(control, on=KEYS, how="left",
                           suffixes=("_t", "_c")).fillna({"cov_c": 0, "edited_c": 0})
    merged = merged.rename(columns={"cov_t": "cov_t", "edited_t": "ed_t",
                                    "cov_c": "cov_c", "edited_c": "ed_c"})

    before = len(merged)
    merged = merged[merged.cov_t >= args.min_cov].copy()
    log.info("  coverage filter >=%d: %d of %d positions kept",
             args.min_cov, len(merged), before)
    if merged.empty:
        raise SystemExit("no positions survived the coverage filter")

    merged["rate_t"] = merged.ed_t / merged.cov_t
    merged["rate_c"] = merged.ed_c / merged.cov_c.where(merged.cov_c > 0)
    merged["rate_c"] = merged.rate_c.fillna(0.0)
    merged["delta"] = (merged.rate_t - merged.rate_c).clip(lower=0.0)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(args.out, index=False)

    index_t = 100.0 * merged.ed_t.sum() / merged.cov_t.sum()
    index_c = (100.0 * merged.ed_c.sum() / merged.cov_c.sum()
               if merged.cov_c.sum() > 0 else float("nan"))
    log.info("  treated index %.4f%%, control index %.4f%%", index_t, index_c)
    log.info("  wrote %s (%d positions, %d genes)",
             args.out, len(merged), merged.gene.nunique())


if __name__ == "__main__":
    main()
