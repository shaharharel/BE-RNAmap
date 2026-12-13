# BE-RNAmap

Predicting guide-independent RNA off-target susceptibility of base editors from
sequence and predicted secondary structure.

Base editors deaminate RNA at positions they were never aimed at. The editing is
stochastic and spread over thousands of weakly edited positions, so per-site
variant calling misses most of it. BE-RNAmap scores every covered coding
position and ranks positions into panels whose editing index can be measured
directly.

This repository accompanies:

> Harel S, Berlin E, Shmuel-Eidelman M, Chechik G, Levanon EY.
> *Learning the RNA Off-Target Landscape of Base Editors.*

Research data: [10.5281/zenodo.25137527](https://doi.org/10.5281/zenodo.25137527)

## Install

```bash
conda env create -f environment.yml
conda activate be-rnamap
pytest -m "not slow"
```

The pipeline additionally needs the SRA Toolkit, STAR and samtools on `PATH`;
see [docs/reproduction.md](docs/reproduction.md).

Tested on macOS 15 (arm64) and Debian 13 (x86-64), Python 3.11, both resolving
to the same dependency versions and passing the full suite. Windows is
untested; use WSL.

## Quick start

```bash
python examples/walkthrough.py          # as a script
jupyter lab examples/walkthrough.ipynb  # as a notebook
```

Builds a small simulated universe, trains with held-out genes and reports panel
enrichment against coverage and random controls. Two minutes, no genome, no GPU.
The labels are simulated, so this exercises the implementation rather than
measuring predictive performance.

## Usage

### Reproduce the paper

```bash
pipeline/fetch_reference.sh reference
pipeline/01_download.sh PRJNA414340 data/fastq
pipeline/02_align.sh    PRJNA414340 data/fastq data/bam reference/star_hg38
python pipeline/03_extract.py   --project PRJNA414340 --bam-dir data/bam \
                                --out-dir data/positions \
                                --refgene reference/refGene.txt --fasta reference/hg38.fa
python pipeline/04_aggregate.py --project PRJNA414340 --construct REPAIRv1 \
                                --positions-dir data/positions \
                                --out data/labels/REPAIRv1.parquet
python pipeline/05_mask.py      --in data/labels/REPAIRv1.parquet \
                                --out data/labels/REPAIRv1.masked.parquet \
                                --snp reference/dbsnp_common.tsv.gz \
                                --alu reference/rmsk_sine_alu.bed.gz --edit A>G
python pipeline/06_featurize.py --labels data/labels/REPAIRv1.masked.parquet \
                                --fasta reference/hg38.fa \
                                --out-dir data/features/REPAIRv1 --rnafm
python train/run_oof.py         --features data/features/REPAIRv1 \
                                --arm berrnamap --loss focal \
                                --out-dir results/REPAIRv1 --device cuda
```

Fourteen constructs across nine BioProjects are covered;
`pipeline/sample_sheets/datasets.csv` lists them. The full corpus needs roughly
a terabyte of disk, a CUDA GPU for the RNA-FM and training steps, and days
rather than hours. A single small construct such as REPAIRv1 is a much cheaper
starting point.

### Train on your own editor

Add a sample sheet in `pipeline/sample_sheets/` with the same columns as the
existing ones, assigning each run to `treated` or `control`, then run the same
six stages with your project and construct names. Nothing in the model is
specific to the editors in the paper. Use `--loss logmse` for TadA and APOBEC
editors and `--loss focal` for ADAR editors.

### Read the published values

```python
from berrnamap.aggregates import Aggregates
agg = Aggregates.fetch()
agg.table(5)     # Supplementary Table S5
agg.figure(2)    # the values behind Figure 2
```

Fetches the Zenodo archive and returns any deposited figure or table as a data
frame. These are the values as reported; recomputing them means running the
pipeline above.

## Model

Six tokens, one per input block, plus a learned CLS token, through two
transformer layers of width 128 with four heads; the prediction is read off CLS.
The blocks are four RNA-FM vectors pooled over the central 51 nucleotides of
the 201-nt window (mean, max, standard deviation and the target base), a
convolutional summary of the 51x51 ViennaRNA contact map, and 93 hand features
(the central +/-10 one-hot motif, 84 columns, and nine loop-geometry
descriptors). 391,169 parameters.

Training uses `StratifiedGroupKFold(5)` grouped by gene and stratified on
edited-site prevalence, with training folds capped at 400,000 positions, and
AdamW at learning rate 2e-3 and weight decay 1e-4 for 20 fixed epochs at batch
8192. [docs/reproduction.md](docs/reproduction.md) gives the full protocol.

### Comparison arms

Pass any of these to `--arm`. All six share the rows, the gene-grouped folds and
the metric.

| Arm | What it sees | Fitted by |
|---|---|---|
| `berrnamap` | all three blocks | training |
| `rnafm` | the RNA-FM vector of the edited base | training |
| `struct` | contact map and loop geometry | training |
| `motif` | the central one-hot window | training |
| `kmer` | mean rate of the central pentanucleotide | tabulation |
| `pwm` | per-position log-odds over the window | tabulation |

`kmer` and `pwm` need no network, no GPU and no RNA-FM, and finish in seconds.

### Trained parameters

Not distributed with this release. `train/run_oof.py --save-checkpoints` writes
per-fold parameters, and `berrnamap.train.infer_oof` reloads them to regenerate
predictions without retraining.

Parameters written by the original research code use different tensor names for
the same architecture. `berrnamap.checkpoints.load_checkpoint` reads either
naming, reshaping and rescaling nothing, and raises rather than loading in part:

```python
from berrnamap.checkpoints import load_checkpoint
model = load_checkpoint("fold0.pt", arm="berrnamap", device="cpu")
```

## Repository layout

```
berrnamap/     model, features, training protocol, panel metric
pipeline/      six stages from raw reads to model inputs, plus sample sheets
train/         training and out-of-fold evaluation
analysis/      reported statistics, supplementary-table producers,
               robustness analyses, external comparison, deposit tooling
figures/       the producers behind the figures in the paper
reproduce/     diffs regenerated numbers against the manuscript
examples/      a runnable walkthrough on a small simulated universe
docs/          reproduction, data sources, limitations
tests/         unit and end-to-end tests
```

No results file, checkpoint or figure is committed. `analysis/`, `figures/` and
`reproduce/` read inputs you produce with the pipeline; each directory's README
lists what it needs.

## Limitations

Summarised in [docs/limitations.md](docs/limitations.md). In brief: the model
ranks positions rather than estimating editing rates; ADAR outputs are
propensities, not calibrated probabilities; coverage is a confounder and every
panel is reported next to a coverage-ranked control; the scored universe is the
CDS of the longest isoform; structure is predicted, not measured; and
reproduction from raw reads is close but not bit-exact, because aligner and
reference versions shift the alignments.

## License and citation

MIT, see [LICENSE](LICENSE), for this repository's own code.

Dependencies keep their own terms. PyTorch is BSD-3; STAR, samtools, pysam,
RNA-FM and fair-esm are MIT or BSD; the SRA Toolkit is US Government work in the
public domain. **ViennaRNA is the exception**: its licence is free for academic
use but is not OSI-approved and restricts redistribution, and it is required by
every feature build. Commercial users should read its terms. COSMIC and OncoKB
require their own registration and are not redistributed here; see
[docs/data_sources.md](docs/data_sources.md).

Citation metadata is in [CITATION.cff](CITATION.cff). Please cite the paper
and, if you use the deposited aggregate results, the Zenodo record.

## Contact

Shahar Harel, shahar.harel@biu.ac.il
