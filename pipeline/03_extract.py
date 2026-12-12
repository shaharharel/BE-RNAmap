"""Stage 3: per-position editing extraction for every run in one BioProject.

Reads each deduplicated alignment and writes one Parquet of per-position
coverage and edited-read counts over coding sequence. Runs are processed in
parallel and finished outputs are skipped, so an interrupted stage resumes.

    python pipeline/03_extract.py --project PRJNA414340 \
        --bam-dir data/bam --out-dir data/positions \
        --refgene reference/refGene.txt --fasta reference/hg38.fa

Library strandedness is a per-study property and is read from --strand. The
reported corpus was processed as reverse-stranded, which is correct for TruSeq
dUTP protocols; see docs/limitations.md.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import extract_per_position as extractor  # noqa: E402
from berrnamap.datasets import load_sample_sheet  # noqa: E402

log = logging.getLogger("extract")


def one_run(bam, refgene, fasta, strand, out_path, min_mapq, min_bq):
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path.stem, "skipped", 0.0, 0
    start = time.time()
    df = extractor.extract_bam_cc(str(bam), refgene, fasta, strand, None,
                                  min_mapq, min_bq)
    if df.empty:
        raise RuntimeError(f"{bam.name}: no covered CDS positions, check the "
                           f"alignment and the refGene build")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return out_path.stem, "ok", time.time() - start, len(df)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--bam-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--refgene", required=True)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--strand", default="reverse",
                    choices=["reverse", "forward", "unstranded"])
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--min-mapq", type=int, default=25)
    ap.add_argument("--min-bq", type=int, default=30)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    for path, what in [(Path(args.refgene), "refGene table"), (Path(args.fasta), "genome FASTA")]:
        if not path.exists():
            raise SystemExit(f"missing {what}: {path}")

    runs = sorted(set(load_sample_sheet(args.project).run_accession))
    out_dir = args.out_dir / args.project
    bam_dir = args.bam_dir / args.project

    missing = [r for r in runs if not (bam_dir / f"{r}.dedup.bam").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} alignments missing in {bam_dir}, "
                         f"first few: {missing[:5]}. Run stage 2 first.")

    log.info("%s: %d runs, strand=%s, %d processes -> %s",
             args.project, len(runs), args.strand, args.processes, out_dir)

    failures = []
    with ProcessPoolExecutor(max_workers=args.processes) as pool:
        futures = {
            pool.submit(one_run, bam_dir / f"{run}.dedup.bam", args.refgene,
                        args.fasta, args.strand, out_dir / f"{run}.parquet",
                        args.min_mapq, args.min_bq): run
            for run in runs
        }
        for future in as_completed(futures):
            run = futures[future]
            try:
                name, status, seconds, n = future.result()
                log.info("  %s %s n=%d (%.0fs)", name, status, n, seconds)
            except Exception as exc:
                log.error("  %s FAILED: %r", run, exc)
                failures.append(run)

    if failures:
        raise SystemExit(f"{len(failures)} run(s) failed: {failures}")
    log.info("%s complete: %d runs", args.project, len(runs))


if __name__ == "__main__":
    main()
