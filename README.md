# BE-RNAmap

Predicting guide-independent RNA off-target susceptibility of base editors from
sequence and predicted secondary structure.

Base editors deaminate RNA at positions they were never aimed at. The editing is
stochastic and spread over thousands of weakly edited positions, so per-site
variant calling misses most of it. BE-RNAmap predicts, for every covered coding
position, how susceptible it is, and ranks positions into panels whose editing
index can be measured directly.

This repository accompanies:

> Harel S, Berlin E, Shmuel-Eidelman M, Chechik G, Levanon EY.
> *Learning the RNA Off-Target Landscape of Base Editors.*

Research data: [10.5281/zenodo.25137527](https://doi.org/10.5281/zenodo.25137527)

## What is here

Everything needed to go from public sequencing accessions to the paper's
results: the processing pipeline, the model, the training protocol and the
evaluation. Nothing is read from a stored results file, so every number a user
sees is one their own run produced.

```
berrnamap/     model, features, training protocol, panel metric
pipeline/      six stages from raw reads to model inputs, plus sample sheets
train/         training and out-of-fold evaluation
analysis/      the reported statistics, the deposit's builder and validator,
               the robustness producers and the external comparison
figures/       the producers behind the figures in the paper
reproduce/     the harness that diffs regenerated numbers against the paper
examples/      a runnable walkthrough on a small simulated universe
docs/          reproduction, data sources, limitations
tests/         unit and end-to-end tests
```

## Three ways to use this

These answer different questions and cost different amounts. They are not
interchangeable, and only the third is reproduction.

**1. Run the software.** `examples/walkthrough.py` builds a small simulated
universe, trains on it and reports panel enrichment. Two minutes, no genome, no
GPU. It shows that the implementation works. It says nothing about how well the
model predicts real editing, because the labels are simulated.

**2. Read the published numbers.** The aggregate results behind the figures and
tables are deposited at Zenodo,
[doi:10.5281/zenodo.25137527](https://doi.org/10.5281/zenodo.25137527), CC BY
4.0. `berrnamap.aggregates` fetches that archive and returns any deposited
figure or table as a data frame. This gives machine-readable access to the
reported values and lets a table be rebuilt in another format. It is not
recomputation: the deposited values are a checked transcription of the
manuscript's own tables, so agreement with the paper is by construction, not
evidence.

**3. Reproduce the results.** Run the pipeline on the public accessions and
train, as under *Reproduce the paper* below. This recomputes the numbers from
the sequencing data. It is the only one of the three that tests the result, and
it costs roughly a terabyte of disk, a CUDA GPU and days for the full corpus.

No results file is committed here, so nothing you see from this repository was
read out of a stored answer.

Not every analysis in the paper is here. `figures/README.md`,
`reproduce/README.md` and `analysis/robustness/README.md` each state what their
part covers and what it needs to run, and `docs/limitations.md` records what
cannot be reproduced at all.

## Install

```bash
conda env create -f environment.yml
conda activate be-rnamap
pytest -m "not slow"
```

The pipeline additionally needs the SRA Toolkit, STAR and samtools on `PATH`.
Those are not Python packages; see [docs/reproduction.md](docs/reproduction.md).

Tested platforms, both resolving to the same dependency versions and both
passing the full suite:

| Platform | Python | Result |
|---|---|---|
| macOS 15, arm64 | 3.11.18 | 172 passed |
| Debian 13, x86-64 (container) | 3.11.18 | 172 passed |

Windows has not been tried. STAR is awkward there in any case; use WSL.

## Try it in two minutes

```bash
python examples/walkthrough.py          # as a script
jupyter lab examples/walkthrough.ipynb  # as a notebook
```

This builds a small simulated universe, trains with held-out genes, and reports
panel enrichment against coverage and random controls. It needs no genome and
no GPU. The universe is simulated, so it demonstrates that the machinery works,
not how well the model performs.

## Reproduce the paper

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
`pipeline/sample_sheets/datasets.csv` lists them. This is a serious computation:
roughly a terabyte of disk, a CUDA GPU for the RNA-FM and training steps, and
days rather than hours for the full corpus. A single small construct such as
REPAIRv1 is far cheaper and is the right place to start.

## Train on your own editor

Add a sample sheet in `pipeline/sample_sheets/` with the same columns as the
existing ones, assigning each run to `treated` or `control`, then run the same
six stages with your project and construct names. Nothing in the model is
specific to the editors in the paper; it reads sequence and structure around a
candidate base. Use `--loss logmse` for TadA and APOBEC editors and
`--loss focal` for ADAR editors, for the reason given in
[docs/limitations.md](docs/limitations.md).

## Model

Six tokens, one per input block, plus a learned CLS token, through two
transformer layers of width 128 with four heads; the prediction is read off CLS.
The blocks are four pooled RNA-FM vectors of the 201-nt window, a convolutional
summary of the 51x51 ViennaRNA contact map, and 93 hand features (the central
one-hot motif and nine loop-geometry descriptors).

### Comparison arms

Pass any of these to `--arm`. All six share the rows, the gene-grouped folds and
the metric, so a difference between them is a difference in method.

| Arm | What it sees | Fitted by |
|---|---|---|
| `berrnamap` | all three blocks | training |
| `rnafm` | the RNA-FM vector of the edited base | training |
| `struct` | contact map and loop geometry | training |
| `motif` | the central one-hot window | training |
| `kmer` | mean rate of the central pentanucleotide | tabulation |
| `pwm` | per-position log-odds over the window | tabulation |

`kmer` and `pwm` are model-free: no network, no GPU, no RNA-FM, and they finish
in seconds. They are the floor the model has to clear, and for the APOBEC
editors `kmer` is a demanding one.

## Trained parameters

Not distributed with this release. `train/run_oof.py --save-checkpoints` writes
per-fold parameters, and `berrnamap.train.infer_oof` reloads them to regenerate
predictions without retraining.

Modules were renamed for readability in this release, so parameters written by
the original research code use different names for the same tensors. The
architecture is unchanged, and `berrnamap.checkpoints.load_checkpoint` reads
either naming:

```python
from berrnamap.checkpoints import load_checkpoint
model = load_checkpoint("fold0.pt", arm="berrnamap", device="cpu")
```

The translation is nominal: no tensor is reshaped, reordered or rescaled, and a
checkpoint that does not translate completely raises rather than loading in
part, which would leave layers randomly initialised and quietly give wrong
predictions. `tests/test_checkpoints.py` asserts that a translated checkpoint
reproduces the original model's outputs exactly.

## License and citation

MIT, see [LICENSE](LICENSE), which covers this repository's own code.

Dependencies keep their own terms. PyTorch is BSD-3; STAR, samtools, pysam,
RNA-FM and fair-esm are MIT or BSD; the SRA Toolkit is US Government work in the
public domain. **ViennaRNA is the exception**: it carries a custom licence that
is free for academic use but is not OSI-approved and restricts redistribution.
It is a required dependency of every feature build. Commercial users should read
its terms before relying on this pipeline. COSMIC and OncoKB, used only by the
optional annotation analyses, require their own registration and are not
redistributed here; see [docs/data_sources.md](docs/data_sources.md).

Citation metadata is in
[CITATION.cff](CITATION.cff). Please cite the paper and, if you use the
deposited aggregate results, the Zenodo record.

## Contact

Shahar Harel, shahar.harel@biu.ac.il
