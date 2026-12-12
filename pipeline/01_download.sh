#!/usr/bin/env bash
# Download the sequencing runs for one BioProject into FASTQ.
#
#   pipeline/01_download.sh PRJNA414340 data/fastq
#
# Runs are read from pipeline/sample_sheets/<BioProject>.csv, so only the runs
# the study actually uses are fetched, not the whole project. Already-downloaded
# runs are skipped, so the script is safe to re-run after an interruption.
#
# Requires the SRA Toolkit (prefetch, fasterq-dump) on PATH.
set -euo pipefail

PROJECT="${1:?usage: 01_download.sh <BioProject> <output-dir>}"
OUTDIR="${2:?usage: 01_download.sh <BioProject> <output-dir>}"
THREADS="${THREADS:-8}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHEET="$HERE/sample_sheets/${PROJECT}.csv"

[ -f "$SHEET" ] || { echo "no sample sheet: $SHEET" >&2; exit 1; }
command -v prefetch     >/dev/null || { echo "prefetch not found (SRA Toolkit)" >&2; exit 1; }
command -v fasterq-dump >/dev/null || { echo "fasterq-dump not found (SRA Toolkit)" >&2; exit 1; }

mkdir -p "$OUTDIR/$PROJECT"
RUNS=$(tail -n +2 "$SHEET" | cut -d, -f1 | sort -u)
TOTAL=$(echo "$RUNS" | wc -l | tr -d ' ')
echo "[download] $PROJECT: $TOTAL distinct runs -> $OUTDIR/$PROJECT"

i=0
for RUN in $RUNS; do
  i=$((i + 1))
  if compgen -G "$OUTDIR/$PROJECT/${RUN}*.fastq.gz" >/dev/null; then
    echo "  [$i/$TOTAL] $RUN already present, skipping"
    continue
  fi
  echo "  [$i/$TOTAL] $RUN"
  prefetch --max-size u --output-directory "$OUTDIR/$PROJECT" "$RUN"
  fasterq-dump --split-files --threads "$THREADS" \
               --outdir "$OUTDIR/$PROJECT" "$OUTDIR/$PROJECT/$RUN"
  gzip -f "$OUTDIR/$PROJECT/${RUN}"*.fastq
  rm -rf "${OUTDIR:?}/$PROJECT/$RUN"
done

echo "[download] $PROJECT complete"
