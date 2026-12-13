#!/usr/bin/env python
"""cds_sequences.py -- extract the canonical CDS sequence of every gene in the two development universes.

Step 1 of the nearest-training-gene similarity analysis. Reads canonical_coding_exons.csv (the same
longest-isoform CDS definition the labels use), concatenates each gene's exons in transcript order,
reverse-complements the minus strand, and writes one FASTA plus a length table.

Exon coordinates are treated as 1-based inclusive, so the fetch is [start-1, end). A one-base
convention error would shift every gene identically and cannot change a between-gene similarity,
which is all this sequence is used for.
"""
import os, sys
import numpy as np
import pandas as pd
import pysam

ROOT = os.environ.get("BERNAMAP_REPO", os.getcwd())
OUT = os.path.dirname(os.path.abspath(__file__))
EXONS = f"{ROOT}/data/processed/canonical_coding_exons.csv"
FA = f"{ROOT}/data/ref/hg38.fa"
UNIS = {
    "PRJNA565401_ABEmax": f"{ROOT}/experiments/phase4_arch/out/uni_PRJNA565401_ABEmax",
    "PRJNA498063": f"{ROOT}/experiments/phase4_arch/out/uni_PRJNA498063",
}
COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def genes_in_universes():
    gs = set()
    for name, d in UNIS.items():
        import glob
        g = set()
        for m in sorted(glob.glob(os.path.join(d, "meta_*.parquet"))):
            g |= set(pd.read_parquet(m, columns=["gene"]).gene.astype(str).unique())
        print(f"[{name}] {len(g):,} genes", flush=True)
        gs |= g
    print(f"[union] {len(gs):,} genes", flush=True)
    return gs


def main():
    want = genes_in_universes()
    ex = pd.read_csv(EXONS)
    ex = ex[ex.gene.astype(str).isin(want)].copy()
    ex["gene"] = ex.gene.astype(str)
    print(f"[exons] {len(ex):,} exons covering {ex.gene.nunique():,} of the {len(want):,} wanted",
          flush=True)

    fa = pysam.FastaFile(FA)
    chroms = set(fa.references)
    n_out, n_skip, lens = 0, 0, []
    with open(os.path.join(OUT, "cds.fa"), "w") as fh:
        for gene, grp in ex.groupby("gene", sort=True):
            c = str(grp.chrom.iloc[0])
            if c not in chroms:
                n_skip += 1
                continue
            grp = grp.sort_values("exon_num")
            try:
                seq = "".join(fa.fetch(c, int(s) - 1, int(e))
                              for s, e in zip(grp.start, grp.end)).upper()
            except Exception as err:
                print(f"  skip {gene}: {err}", flush=True)
                n_skip += 1
                continue
            if str(grp.strand.iloc[0]) == "-":
                seq = seq.translate(COMP)[::-1]
            if len(seq) < 60:
                n_skip += 1
                continue
            fh.write(f">{gene}\n{seq}\n")
            lens.append((gene, len(seq)))
            n_out += 1
            if n_out % 2000 == 0:
                print(f"  {n_out:,} written", flush=True)
    pd.DataFrame(lens, columns=["gene", "cds_len"]).to_parquet(
        os.path.join(OUT, "cds_len.parquet"))
    L = np.array([l for _, l in lens])
    print(f"\nWROTE {n_out:,} CDS ({n_skip:,} skipped)  "
          f"len median {int(np.median(L)):,} mean {int(L.mean()):,} total {L.sum()/1e6:.1f} Mb")


if __name__ == "__main__":
    main()
