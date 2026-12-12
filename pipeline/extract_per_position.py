"""Per-position RNA editing extraction over coding sequence.

For one alignment, emit per-position A-to-G or C-to-T counts and coverage over
CDS positions, strand-aware, so that a per-position editing rate becomes a
training label and the coverage-weighted sum over a region becomes its editing
index.

The method follows the editing-index definition: the ratio of A-to-G (or C-to-T)
mismatches to total coverage of A (or C) positions in the CDS of the longest
isoform, read on the gene-sense strand.

Three choices decide whether the numbers are right:

  STRAND   In a reverse-stranded library (TruSeq dUTP) read 2 is sense and read 1
           is antisense. Only reads whose inferred transcript strand matches the
           gene strand are kept, and bases are then read in gene-sense space. A
           sign error here is visible: an ABE sample would show elevated T-to-C
           instead of A-to-G.
  OVERLAP  Paired-end mates overlap, and a fragment counted once per mate is
           counted twice. The pileup engine deduplicates by read name within each
           column. The count_coverage engine does not; see its docstring.
  QUALITY  MAPQ at least 25, base quality at least 30, and duplicate, secondary,
           supplementary and QC-failed reads dropped.

Usage:
    python pipeline/extract_per_position.py \
        --bam aligned/SRR10116227.dedup.bam \
        --refgene reference/refGene.txt \
        --fasta reference/hg38.fa \
        --strand reverse \
        --out positions/SRR10116227.parquet
"""
from __future__ import annotations
import argparse, logging, time
from pathlib import Path
import numpy as np
import pandas as pd
import pysam

log = logging.getLogger("extract")
COMP = {"A": "T", "T": "A", "C": "G", "G": "C", "N": "N"}

REFGENE_COLS = ["bin", "name", "chrom", "strand", "txStart", "txEnd",
                "cdsStart", "cdsEnd", "exonCount", "exonStarts", "exonEnds",
                "score", "name2", "cdsStartStat", "cdsEndStat", "exonFrames"]


def load_cds_genes(refgene_path: str, genes: set[str] | None) -> pd.DataFrame:
    """Longest-isoform-per-gene CDS model (matches Levanon 'longest isoform, CDS only')."""
    df = pd.read_csv(refgene_path, sep="\t", header=None, names=REFGENE_COLS)
    df = df[df["chrom"].str.match(r"^chr([0-9]+|X|Y)$")]  # drop alt/random contigs
    df["cds_len"] = df["cdsEnd"] - df["cdsStart"]
    df = df[df["cds_len"] > 0]
    df = df.sort_values("cds_len", ascending=False).drop_duplicates("name2")
    if genes:
        df = df[df["name2"].isin(genes)]
    return df.reset_index(drop=True)


def cds_exons(row) -> list[tuple[int, int, int]]:
    """Return [(start0, end0, exon_idx)] of CDS-intersected exons, genomic order."""
    es = [int(x) for x in row.exonStarts.rstrip(",").split(",")]
    ee = [int(x) for x in row.exonEnds.rstrip(",").split(",")]
    out = []
    for k, (s, e) in enumerate(zip(es, ee)):
        cs, ce = max(s, row.cdsStart), min(e, row.cdsEnd)
        if cs < ce:
            out.append((cs, ce, k))
    return out


def read_txn_is_plus(aln, strand_mode: str) -> bool | None:
    """Inferred transcript (sense) strand of a read. None = cannot assign (drop)."""
    if strand_mode == "unstranded":
        return None  # caller keeps all; sense taken from gene strand
    rev = aln.is_reverse
    if aln.is_paired:
        r2 = aln.is_read2
        # reverse-stranded: read2 == sense; forward-stranded: read1 == sense
        sense_read = r2 if strand_mode == "reverse" else (not r2)
        # a sense read maps to '+' transcript iff it is not reverse-complemented
        return (not rev) if sense_read else rev
    else:
        # single-end: reverse-stranded read is antisense to transcript
        return rev if strand_mode == "reverse" else (not rev)


def extract_bam(bam_path, refgene_path, fasta_path, strand_mode,
                genes, min_mapq=25, min_bq=30, max_depth=1_000_000,
                trim_edges=0) -> pd.DataFrame:
    # trim_edges: drop bases within <trim_edges> bp of either read end (Levanon
    # RNAEditingIndexer default = 5) -- read-end bases are error-enriched.
    cds = load_cds_genes(refgene_path, genes)
    log.info("genes: %d (longest isoform CDS)", len(cds))
    bam = pysam.AlignmentFile(bam_path, "rb")
    fa = pysam.FastaFile(fasta_path)
    refs = set(bam.references)
    rows = []
    t0 = time.time()
    for gi, row in cds.iterrows():
        if row.chrom not in refs:
            continue
        gstrand = row.strand
        want_plus = (gstrand == "+")
        for (cs, ce, exon_idx) in cds_exons(row):
            for col in bam.pileup(row.chrom, cs, ce, truncate=True, stepper="nofilter",
                                  min_base_quality=min_bq, max_depth=max_depth,
                                  ignore_overlaps=False):
                pos0 = col.reference_pos
                ref = fa.fetch(row.chrom, pos0, pos0 + 1).upper()
                if ref not in ("A", "C", "G", "T"):
                    continue
                sense_ref = ref if gstrand == "+" else COMP[ref]
                if sense_ref not in ("A", "C"):
                    continue  # only A (ABE) and C (CBE) sites carry the signal
                cov = 0
                edited = 0
                seen = {}  # query_name -> base, for mate-overlap dedup
                for pr in col.pileups:
                    if pr.is_del or pr.is_refskip or pr.query_position is None:
                        continue
                    a = pr.alignment
                    if a.is_duplicate or a.is_secondary or a.is_supplementary or a.is_qcfail:
                        continue
                    if a.mapping_quality < min_mapq:
                        continue
                    if trim_edges:
                        ql = a.query_length or (len(a.query_sequence)
                                                if a.query_sequence else 0)
                        if ql and (pr.query_position < trim_edges
                                   or pr.query_position >= ql - trim_edges):
                            continue
                    if strand_mode != "unstranded":
                        tp = read_txn_is_plus(a, strand_mode)
                        if tp is None or tp != want_plus:
                            continue
                    base = a.query_sequence[pr.query_position].upper()
                    if base not in ("A", "C", "G", "T"):
                        continue
                    bq = a.query_qualities[pr.query_position]
                    qn = a.query_name
                    if qn in seen:  # mate overlap: keep higher-BQ base, no double count
                        if bq <= seen[qn][1]:
                            continue
                        # undo the previous mate's contribution before re-adding
                        prev_base = seen[qn][0]
                        cov -= 1
                        if (sense_ref == "A" and prev_base == "G") or \
                           (sense_ref == "C" and prev_base == "T"):
                            edited -= 1
                    sense_base = base if gstrand == "+" else COMP[base]
                    cov += 1
                    if (sense_ref == "A" and sense_base == "G") or \
                       (sense_ref == "C" and sense_base == "T"):
                        edited += 1
                    seen[qn] = (sense_base, bq)
                if cov == 0:
                    continue
                rows.append((row.name2, exon_idx, row.chrom, pos0 + 1, gstrand,
                             sense_ref, cov, edited))
        if (gi + 1) % 200 == 0:
            log.info("  %d/%d genes (%.0fs)", gi + 1, len(cds), time.time() - t0)
    df = pd.DataFrame(rows, columns=["gene", "exon_idx", "chrom", "pos", "strand",
                                     "ref", "cov", "edited"])
    df["rate"] = df["edited"] / df["cov"]
    log.info("positions: %d (%.0fs)", len(df), time.time() - t0)
    return df


def _passes(a, min_mapq) -> bool:
    return (not (a.is_unmapped or a.is_secondary or a.is_supplementary
                 or a.is_qcfail or a.is_duplicate)
            and a.mapping_quality >= min_mapq)


def _make_callback(strand_mode, want_plus, min_mapq):
    if strand_mode == "unstranded":
        return lambda a: _passes(a, min_mapq)

    def cb(a):
        if not _passes(a, min_mapq):
            return False
        tp = read_txn_is_plus(a, strand_mode)
        return tp is not None and tp == want_plus
    return cb


def extract_bam_cc(bam_path, refgene_path, fasta_path, strand_mode,
                   genes, min_mapq=25, min_bq=30) -> pd.DataFrame:
    """Fast base tally via pysam count_coverage.

    Same semantics as extract_bam and roughly read-length times faster, with one
    difference that matters: count_coverage does not deduplicate mate overlaps,
    so a position covered by both mates of a fragment is counted twice. On this
    corpus that inflates coverage by about 1.7x at overlapping positions. It
    cancels in any treated-to-control ratio and in the editing index, which is
    itself a ratio, but it does not cancel in raw coverage. Validate against the
    pileup engine when absolute depth matters."""
    cds = load_cds_genes(refgene_path, genes)
    log.info("genes: %d (longest isoform CDS) [count_coverage]", len(cds))
    bam = pysam.AlignmentFile(bam_path, "rb")
    fa = pysam.FastaFile(fasta_path)
    refs = set(bam.references)
    rows = []
    t0 = time.time()
    for gi, row in cds.iterrows():
        if row.chrom not in refs:
            continue
        gstrand = row.strand
        want_plus = (gstrand == "+")
        cb = _make_callback(strand_mode, want_plus, min_mapq)
        for (cs, ce, exon_idx) in cds_exons(row):
            cov_a, cov_c, cov_g, cov_t = bam.count_coverage(
                row.chrom, cs, ce, quality_threshold=min_bq, read_callback=cb)
            seq = fa.fetch(row.chrom, cs, ce).upper()
            for i in range(ce - cs):
                ref = seq[i]
                if ref not in "ACGT":
                    continue
                sense_ref = ref if gstrand == "+" else COMP[ref]
                if sense_ref not in ("A", "C"):
                    continue
                a, c, g, t = cov_a[i], cov_c[i], cov_g[i], cov_t[i]
                cov = a + c + g + t
                if cov == 0:
                    continue
                if sense_ref == "A":               # A->G edit
                    edited = g if gstrand == "+" else c   # sense G == genomic C on minus
                else:                               # C->T edit
                    edited = t if gstrand == "+" else a   # sense T == genomic A on minus
                rows.append((row.name2, exon_idx, row.chrom, cs + i + 1, gstrand,
                             sense_ref, cov, edited))
        if (gi + 1) % 2000 == 0:
            log.info("  %d/%d genes (%.0fs)", gi + 1, len(cds), time.time() - t0)
    df = pd.DataFrame(rows, columns=["gene", "exon_idx", "chrom", "pos", "strand",
                                     "ref", "cov", "edited"])
    df["rate"] = df["edited"] / df["cov"]
    log.info("positions: %d (%.0fs)", len(df), time.time() - t0)
    return df


def gene_index(df: pd.DataFrame, ref_base: str, min_cov=1) -> pd.DataFrame:
    """Editing index per gene = sum(edited)/sum(cov) over <ref_base> positions."""
    sub = df[(df["ref"] == ref_base) & (df["cov"] >= min_cov)]
    g = sub.groupby("gene").agg(edited=("edited", "sum"), cov=("cov", "sum"),
                                n_sites=("pos", "count")).reset_index()
    g["index_pct"] = 100.0 * g["edited"] / g["cov"]
    return g.sort_values("index_pct", ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bam", required=True)
    ap.add_argument("--refgene", required=True)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--strand", choices=["reverse", "forward", "unstranded"], default="reverse")
    ap.add_argument("--genes", default=None, help="comma list (smoke) or omit for all CDS genes")
    ap.add_argument("--min-mapq", type=int, default=25)
    ap.add_argument("--min-bq", type=int, default=30)
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", choices=["count_coverage", "pileup"], default="count_coverage")
    ap.add_argument("--summary", action="store_true", help="print gene A->G and C->T index")
    ap.add_argument("--dbsnp", default=None,
                    help="common-SNP table (tsv/bed: chrom<TAB>pos 1-based, or BED 0-based "
                         "if --dbsnp-bed); these positions are SKIPPED from both coverage and "
                         "mismatches (Levanon method: dbSNP150 common excluded).")
    ap.add_argument("--dbsnp-bed", action="store_true", help="treat --dbsnp as 0-based BED")
    ap.add_argument("--trim-edges", type=int, default=0,
                    help="drop bases within N bp of either read end (Levanon default 5; "
                         "requires --engine pileup).")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    genes = set(g.strip() for g in args.genes.split(",")) if args.genes else None
    engine = args.engine
    if args.trim_edges and engine == "count_coverage":
        log.warning("--trim-edges requires the pileup engine; switching engine to pileup")
        engine = "pileup"
    if engine == "pileup":
        df = extract_bam(args.bam, args.refgene, args.fasta, args.strand, genes,
                         args.min_mapq, args.min_bq, trim_edges=args.trim_edges)
    else:
        df = extract_bam_cc(args.bam, args.refgene, args.fasta, args.strand, genes,
                            args.min_mapq, args.min_bq)
    if args.dbsnp:                                  # SNP masking: drop SNP positions entirely
        snp = pd.read_csv(args.dbsnp, sep="\t", header=None, usecols=[0, 1],
                          names=["chrom", "p"], dtype={"chrom": str})
        snp["pos"] = snp["p"] + 1 if args.dbsnp_bed else snp["p"]   # -> 1-based
        before = len(df)
        df = df.merge(snp[["chrom", "pos"]].assign(_snp=1), on=["chrom", "pos"], how="left")
        df = df[df["_snp"].isna()].drop(columns="_snp")
        log.info("dbSNP mask: dropped %d/%d positions (%d common SNPs loaded)",
                 before - len(df), before, len(snp))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    log.info("wrote %s", args.out)

    if args.summary:
        for rb, label in [("A", "A->G (ABE)"), ("C", "C->T (CBE)")]:
            gi = gene_index(df, rb)
            glob = 100.0 * gi["edited"].sum() / max(gi["cov"].sum(), 1)
            print(f"\n=== {label} | global CDS index = {glob:.4f}% "
                  f"({int(gi['edited'].sum())}/{int(gi['cov'].sum())}) ===")
            print(gi.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
