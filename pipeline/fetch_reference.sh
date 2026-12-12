#!/usr/bin/env bash
# Fetch the reference data the pipeline needs. All sources here are free and
# redistributable, so this script needs no credentials.
#
#   pipeline/fetch_reference.sh reference
#
# Downloads, into the given directory:
#   hg38.fa                   genome, UCSC
#   refGene.txt               gene models, UCSC
#   dbsnp_common.tsv.gz       common SNPs (MAF >= 1%), UCSC snp151Common
#   rmsk_sine_alu.bed.gz      Alu and SINE repeats, UCSC RepeatMasker
#
# A STAR index is built separately and needs roughly 32 GB of RAM:
#   STAR --runMode genomeGenerate --genomeDir reference/star_hg38 \
#        --genomeFastaFiles reference/hg38.fa --sjdbGTFfile <gtf> --runThreadN 16
#
# The analyses under analysis/ that annotate predictions with ClinVar, gnomAD or
# AlphaMissense fetch their own inputs and are optional; see docs/data_sources.md.
set -euo pipefail

OUTDIR="${1:?usage: fetch_reference.sh <output-dir>}"
UCSC="https://hgdownload.soe.ucsc.edu/goldenPath/hg38"
mkdir -p "$OUTDIR"
cd "$OUTDIR"

need() { command -v "$1" >/dev/null || { echo "$1 not found" >&2; exit 1; }; }
need curl
need gzip

fetch() {  # fetch <url> <output>
  if [ -s "$2" ]; then echo "  $2 already present, skipping"; return; fi
  echo "  fetching $2"
  curl -fL --retry 3 -o "$2.part" "$1"
  mv "$2.part" "$2"
}

echo "[reference] genome"
if [ ! -s hg38.fa ]; then
  fetch "$UCSC/bigZips/hg38.fa.gz" hg38.fa.gz
  gunzip -c hg38.fa.gz > hg38.fa
fi
command -v samtools >/dev/null && [ ! -s hg38.fa.fai ] && samtools faidx hg38.fa

echo "[reference] gene models"
if [ ! -s refGene.txt ]; then
  fetch "$UCSC/database/refGene.txt.gz" refGene.txt.gz
  gunzip -c refGene.txt.gz > refGene.txt
fi

echo "[reference] common SNPs"
if [ ! -s dbsnp_common.tsv.gz ]; then
  fetch "$UCSC/database/snp151Common.txt.gz" snp151Common.txt.gz
  # UCSC columns: bin chrom chromStart chromEnd name ... refNCBI ... observed
  # Emit chrom, 1-based position, ref, observed alleles.
  gunzip -c snp151Common.txt.gz \
    | awk -F'\t' 'BEGIN{OFS="\t"} {print $2, $4, $8, $10}' \
    | gzip > dbsnp_common.tsv.gz
fi

echo "[reference] Alu and SINE repeats"
if [ ! -s rmsk_sine_alu.bed.gz ]; then
  fetch "$UCSC/database/rmsk.txt.gz" rmsk.txt.gz
  # rmsk columns: ... genoName(6) genoStart(7) genoEnd(8) ... repName(11) repClass(12)
  gunzip -c rmsk.txt.gz \
    | awk -F'\t' 'BEGIN{OFS="\t"} $12=="SINE" || $11 ~ /^Alu/ {print $6, $7, $8, $11}' \
    | gzip > rmsk_sine_alu.bed.gz
fi

echo "[reference] done. Contents of $OUTDIR:"
ls -lh hg38.fa refGene.txt dbsnp_common.tsv.gz rmsk_sine_alu.bed.gz 2>/dev/null
