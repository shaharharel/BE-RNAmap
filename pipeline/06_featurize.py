"""Stage 6: build model inputs for every labelled position.

Turns a per-construct label table into the three feature blocks the model reads:
the 93-column hand block (motif one-hot plus loop geometry), the bit-packed
51x51 contact map, and optionally the RNA-FM embedding.

    python pipeline/06_featurize.py \
        --labels data/labels/REPAIRv1.masked.parquet \
        --fasta reference/hg38.fa \
        --out-dir data/features/REPAIRv1

Output, written in shards so a large universe does not have to fit in memory:
    meta_<i>.parquet   position identity, coverage, rates, the training target
    hand_<i>.npy       (n, 93) float32
    contact_<i>.npy    (n, 326) uint8, bit-packed; unpack with features.unpack_contacts
    rnafm_<i>.npy      (n, 2560) float32, only with --rnafm

ViennaRNA folding dominates the runtime and is the reason this stage is
parallelised. RNA-FM needs a GPU to be practical; without --rnafm the hand and
structure arms still train, but the full model does not, since it reads all
three blocks.
"""
from __future__ import annotations

import argparse
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from berrnamap.features import (  # noqa: E402
    CONTACT_SIZE, HAND_DIM, contact_map, hand_features, pack_contacts, sense_window,
)

log = logging.getLogger("featurize")

_FASTA = None


def _init(fasta_path):
    global _FASTA
    import pysam
    _FASTA = pysam.FastaFile(fasta_path)


def _one(task):
    chrom, pos, strand = task
    seq = sense_window(_FASTA, chrom, int(pos), strand)
    if seq is None:
        return None
    hand = hand_features(seq)
    contact = contact_map(seq)
    if hand is None or contact is None:
        return None
    return hand, contact


def featurize_shard(frame, fasta_path, processes):
    tasks = list(zip(frame.chrom, frame.pos, frame.strand))
    with ProcessPoolExecutor(max_workers=processes,
                             initializer=_init, initargs=(fasta_path,)) as pool:
        results = list(pool.map(_one, tasks, chunksize=256))

    keep = [i for i, r in enumerate(results) if r is not None]
    if not keep:
        return None, None, None
    hand = np.stack([results[i][0] for i in keep]).astype(np.float32)
    contact = pack_contacts(np.stack([results[i][1] for i in keep]))
    return frame.iloc[keep].reset_index(drop=True), hand, contact


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--shard-size", type=int, default=200_000)
    ap.add_argument("--processes", type=int, default=8)
    ap.add_argument("--target", default="rate_t", choices=["rate_t", "delta"],
                    help="rate_t for TadA and APOBEC editors, delta for ADAR")
    ap.add_argument("--rnafm", action="store_true",
                    help="also compute RNA-FM embeddings (needs a GPU)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    if not args.labels.exists():
        raise SystemExit(f"missing labels: {args.labels}. Run stages 4 and 5 first.")
    if not Path(args.fasta).exists():
        raise SystemExit(f"missing genome FASTA: {args.fasta}")

    labels = pd.read_parquet(args.labels)
    required = {"gene", "chrom", "pos", "strand", "cov_t", "ed_t", args.target}
    missing = required - set(labels.columns)
    if missing:
        raise SystemExit(f"labels are missing columns: {sorted(missing)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    n_shards = max(1, -(-len(labels) // args.shard_size))
    log.info("%d positions -> %d shard(s) in %s", len(labels), n_shards, args.out_dir)

    kept_total = 0
    for i in range(n_shards):
        meta_path = args.out_dir / f"meta_{i:04d}.parquet"
        if meta_path.exists():
            log.info("  shard %d already built, skipping", i)
            kept_total += len(pd.read_parquet(meta_path, columns=["pos"]))
            continue

        chunk = labels.iloc[i * args.shard_size:(i + 1) * args.shard_size]
        meta, hand, contact = featurize_shard(chunk, args.fasta, args.processes)
        if meta is None:
            log.warning("  shard %d produced no usable positions", i)
            continue

        meta = meta.assign(target=meta[args.target].astype(np.float32))
        meta.to_parquet(meta_path, index=False)
        np.save(args.out_dir / f"hand_{i:04d}.npy", hand)
        np.save(args.out_dir / f"contact_{i:04d}.npy", contact)
        kept_total += len(meta)
        log.info("  shard %d: %d of %d positions featurized",
                 i, len(meta), len(chunk))

        if args.rnafm:
            from rnafm_embed import embed_shard  # local import: needs torch and a GPU
            np.save(args.out_dir / f"rnafm_{i:04d}.npy",
                    embed_shard(meta, args.fasta))

    if kept_total == 0:
        raise SystemExit("no positions were featurized; check the FASTA matches "
                         "the coordinates in the label table")
    dropped = len(labels) - kept_total
    log.info("done: %d featurized, %d dropped (window off-contig, ambiguous base, "
             "or fold failure)", kept_total, dropped)


if __name__ == "__main__":
    main()
