# Reproduction

How to go from public accessions to the paper's results. No stored results are
read at any point: every number comes out of your own run.

## What it costs

A single small construct, REPAIRv1 with one treated and one control library, is
the cheapest honest end-to-end run: a few hours and roughly 60 GB of disk. The
full corpus of fourteen constructs is days of compute and roughly a terabyte.

| Stage | Bound by | Needs a GPU |
|---|---|---|
| 1 download | network | no |
| 2 align | CPU and disk | no |
| 3 extract positions | CPU | no |
| 4 aggregate | memory | no |
| 5 mask | CPU | no |
| 6 featurize | CPU for ViennaRNA, GPU for RNA-FM | for `--rnafm` |
| 7 train | GPU | for the full model |

The single-modality arms train on CPU for a construct of a few hundred thousand
positions. The full model on a multi-million-position universe wants a CUDA GPU.

## Prerequisites

```bash
conda env create -f environment.yml
conda activate be-rnamap
```

Three command-line tools are not Python packages and must be on `PATH`:

| Tool | Used by | Install |
|---|---|---|
| SRA Toolkit | stage 1 | `conda install -c bioconda sra-tools` |
| STAR | stage 2 | `conda install -c bioconda star` |
| samtools | stages 2 and 3 | `conda install -c bioconda samtools` |

Check the install before committing to a long run:

```bash
pytest -m "not slow"     # seconds
pytest                   # minutes, includes the end-to-end test
python examples/walkthrough.py
```

## Reference data

```bash
pipeline/fetch_reference.sh reference
STAR --runMode genomeGenerate --genomeDir reference/star_hg38 \
     --genomeFastaFiles reference/hg38.fa --runThreadN 16
```

The index build needs about 32 GB of RAM.

## One construct, end to end

Using REPAIRv1 as the worked example. Substitute any row of
`pipeline/sample_sheets/datasets.csv`.

```bash
PROJECT=PRJNA414340
CONSTRUCT=REPAIRv1

pipeline/01_download.sh $PROJECT data/fastq
pipeline/02_align.sh    $PROJECT data/fastq data/bam reference/star_hg38

python pipeline/03_extract.py --project $PROJECT \
    --bam-dir data/bam --out-dir data/positions \
    --refgene reference/refGene.txt --fasta reference/hg38.fa \
    --strand reverse --processes 8

python pipeline/04_aggregate.py --project $PROJECT --construct $CONSTRUCT \
    --positions-dir data/positions --out data/labels/$CONSTRUCT.parquet

python pipeline/05_mask.py --in data/labels/$CONSTRUCT.parquet \
    --out data/labels/$CONSTRUCT.masked.parquet \
    --snp reference/dbsnp_common.tsv.gz \
    --alu reference/rmsk_sine_alu.bed.gz --edit A>G

python pipeline/06_featurize.py --labels data/labels/$CONSTRUCT.masked.parquet \
    --fasta reference/hg38.fa --out-dir data/features/$CONSTRUCT \
    --target delta --rnafm --processes 8

python train/run_oof.py --features data/features/$CONSTRUCT \
    --arm berrnamap --loss focal --out-dir results/$CONSTRUCT --device cuda

# the two model-free baselines, for comparison: seconds, CPU, no RNA-FM needed
python train/run_oof.py --features out/uni_$CONSTRUCT \
    --arm kmer --out-dir results/${CONSTRUCT}_kmer
python train/run_oof.py --features out/uni_$CONSTRUCT \
    --arm pwm --out-dir results/${CONSTRUCT}_pwm
```

Every stage is resumable: finished outputs are skipped, so an interrupted run
continues where it stopped.

## Choosing the target and the loss

This is the one choice that is not the same for every construct, and getting it
wrong produces plausible numbers that mean nothing.

| Deaminase class | `--target` (stage 6) | `--loss` (training) |
|---|---|---|
| TadA (ABE) | `rate_t` | `logmse` |
| APOBEC (CBE) | `rate_t` | `logmse` |
| ADAR | `delta` | `focal` |

ADAR editors are modelled on the clipped treated-minus-control difference
because endogenous A-to-I editing contributes to the treated rate on its own.
See [limitations.md](limitations.md).

`editor_type` in the sample sheets tells you which class a construct is.

## What a run produces

In `results/<construct>/`:

| File | Contents |
|---|---|
| `oof_predictions.parquet` | one row per position, with its held-out prediction |
| `panel_enrichment.csv` | enrichment at each panel size, with controls and intervals |
| `run_config.json` | the parameters the run used |
| `fold*.pt` | per-fold parameters, with `--save-checkpoints` |

Read `panel_enrichment.csv` across its columns, not down one: `model_enrichment`
above 1 with an interval excluding 1 means the ranking carries information,
`coverage_enrichment` near 1 means it is not merely read depth, and
`random_enrichment` near 1 confirms the floor.

## The training protocol

Fixed across every arm and construct, so ablation rows and cross-editor
comparisons stay like-for-like:

- five folds, `StratifiedGroupKFold(5, shuffle=True, random_state=0)` grouped by
  gene and stratified on edited-site prevalence
- training folds capped at 400,000 positions, keeping every edited position and
  subsampling unedited ones to at least a one-to-one balance
- AdamW, learning rate 2e-3, weight decay 1e-4, 20 fixed epochs, batch 8192
- no validation split and no early stopping

Every position is scored only by the fold model that held its gene out, and the
five held-out blocks are concatenated into one ranking.

## How close should it come

Training is seeded and deterministic on CPU for fixed inputs, and saved
parameters regenerate their predictions exactly; the test suite asserts both.
The path from reads is not bit-exact, because aligner version, index build and
reference release all perturb alignments slightly and those shifts carry into
coverage and rates. Expect close agreement, not identity.

## Your own editor

Write a sample sheet at `pipeline/sample_sheets/<BioProject>.csv` with the
columns the existing sheets use:

```
run_accession,bioproject,construct,deaminase,editor_type,condition,replicate
```

`condition` is `treated` or `control`, and `editor_type` is `ABE`, `CBE` or
`ADAR`, which selects the target and loss above. Then run the same stages. If
you also add a row to `datasets.csv`, the test suite will check your sheet's
counts against it.
