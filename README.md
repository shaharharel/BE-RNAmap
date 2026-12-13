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
analysis/      the reported statistics
examples/      a runnable walkthrough on a small simulated universe
docs/          reproduction, data sources, limitations
tests/         unit and end-to-end tests
```

## Install

```bash
conda env create -f environment.yml
conda activate be-rnamap
pytest -m "not slow"
```

The pipeline additionally needs the SRA Toolkit, STAR and samtools on `PATH`.
Those are not Python packages; see [docs/reproduction.md](docs/reproduction.md).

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

Three single-modality arms, `motif`, `rnafm` and `struct`, train under the same
protocol and are what the modality ablation compares against.

## Trained parameters

Not distributed with this release. `train/run_oof.py --save-checkpoints` writes
per-fold parameters, and `berrnamap.train.infer_oof` reloads them to regenerate
predictions without retraining.

## License and citation

MIT, see [LICENSE](LICENSE). Citation metadata is in
[CITATION.cff](CITATION.cff). Please cite the paper and, if you use the
deposited aggregate results, the Zenodo record.

## Contact

Shahar Harel, shahar.harel@biu.ac.il
