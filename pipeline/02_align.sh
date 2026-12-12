#!/usr/bin/env bash
# Align one BioProject's FASTQ to hg38 and remove PCR duplicates.
#
#   pipeline/02_align.sh PRJNA414340 data/fastq data/bam reference/star_hg38
#
# Only uniquely mapping reads are kept (--outFilterMultimapNmax 1), because a
# multi-mapping read cannot be assigned to a transcript strand and would corrupt
# the per-position editing rate. MD and NM tags are emitted so mismatches can be
# read back without the genome.
#
# Duplicates are removed rather than flagged: a PCR duplicate of an edited read
# inflates both the edited count and the coverage at that position.
#
# Requires STAR and samtools on PATH. Re-running skips finished alignments.
set -euo pipefail

PROJECT="${1:?usage: 02_align.sh <BioProject> <fastq-dir> <bam-dir> <star-index>}"
FASTQDIR="${2:?}"
BAMDIR="${3:?}"
STAR_INDEX="${4:?}"
THREADS="${THREADS:-16}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHEET="$HERE/sample_sheets/${PROJECT}.csv"

[ -f "$SHEET" ]        || { echo "no sample sheet: $SHEET" >&2; exit 1; }
[ -d "$STAR_INDEX" ]   || { echo "no STAR index: $STAR_INDEX" >&2; exit 1; }
command -v STAR     >/dev/null || { echo "STAR not found" >&2; exit 1; }
command -v samtools >/dev/null || { echo "samtools not found" >&2; exit 1; }

mkdir -p "$BAMDIR/$PROJECT"
RUNS=$(tail -n +2 "$SHEET" | cut -d, -f1 | sort -u)
TOTAL=$(echo "$RUNS" | wc -l | tr -d ' ')
echo "[align] $PROJECT: $TOTAL runs -> $BAMDIR/$PROJECT"

i=0
for RUN in $RUNS; do
  i=$((i + 1))
  FINAL="$BAMDIR/$PROJECT/${RUN}.dedup.bam"
  if [ -s "$FINAL" ]; then
    echo "  [$i/$TOTAL] $RUN already aligned, skipping"
    continue
  fi

  R1="$FASTQDIR/$PROJECT/${RUN}_1.fastq.gz"
  R2="$FASTQDIR/$PROJECT/${RUN}_2.fastq.gz"
  SINGLE="$FASTQDIR/$PROJECT/${RUN}.fastq.gz"
  if   [ -s "$R1" ] && [ -s "$R2" ]; then READS="$R1 $R2"; LAYOUT=paired
  elif [ -s "$SINGLE" ];               then READS="$SINGLE"; LAYOUT=single
  else echo "no FASTQ for $RUN in $FASTQDIR/$PROJECT" >&2; exit 1
  fi

  echo "  [$i/$TOTAL] $RUN ($LAYOUT)"
  WORK="$BAMDIR/$PROJECT/_work_$RUN"
  mkdir -p "$WORK"
  STAR --runMode alignReads \
       --runThreadN "$THREADS" \
       --genomeDir "$STAR_INDEX" \
       --readFilesIn $READS \
       --readFilesCommand zcat \
       --outFileNamePrefix "$WORK/" \
       --outSAMtype BAM SortedByCoordinate \
       --outSAMattributes NH HI AS nM MD NM \
       --outFilterMultimapNmax 1

  samtools sort -@ "$THREADS" -n -O bam "$WORK/Aligned.sortedByCoord.out.bam" \
    | samtools fixmate -m -@ "$THREADS" - - \
    | samtools sort -@ "$THREADS" -O bam - \
    | samtools markdup -r -@ "$THREADS" - "$FINAL"
  samtools index "$FINAL"
  rm -rf "$WORK"
done

echo "[align] $PROJECT complete"
