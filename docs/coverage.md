# Coverage: what this repository reproduces

This repository holds the method: the path from public sequencing accessions to
a ranked susceptibility panel. It does not hold every analysis in the paper.
This page says exactly which is which, so nobody has to infer it from the file
listing.

Four things are tracked separately for each figure and table, because they fail
independently:

- **Deposited results**: whether the aggregate numbers behind it are in the
  Zenodo archive.
- **Analysis code**: whether the code that produces it is in this repository.
- **Reproduction verified**: whether anyone has actually re-run it end to end
  and recovered the published value. This column is mostly "no", and that is the
  honest state of it.
- **Constraints**: external data, licensing or scope limits.

Aggregate results for the figures and tables are deposited at Zenodo under
[doi:10.5281/zenodo.25137527](https://doi.org/10.5281/zenodo.25137527), CC BY
4.0. That archive carries its own `MANIFEST.csv` mapping every figure and table
to the file supporting it, plus a data dictionary. Nothing from it is committed
here.

## Main figures

| Figure | Subject | Deposited results | Analysis code | Reproduction verified | Constraints |
|---|---|---|---|---|---|
| 1 | Framework overview | Conceptual, none | n/a | n/a | |
| 2 | Panel editing-index enrichment | Yes | **Yes** (`berrnamap/panel.py`, `train/run_oof.py`) | Demo universe only | Full corpus is days of compute |
| 3 | Cross-construct preference conservation | Group medians only | No | No | |
| 4 | TMEM11 recurrence example | Outside archive scope | No | No | Needs position-level data not deposited |
| 5 | Endogenous-to-engineered transfer | Yes | No | No | Needs the endogenous catalogues |
| 6 | Hotspot genes across datasets | Outside archive scope | Partial (`analysis/gene_hotspots.py`) | Demo universe only | Heatmap and clustering not included |
| 7 | Functional and clinical consequences | Yes | No | No | COSMIC, OncoKB registration |
| 8 | Sequence and structure ablation | Yes | **Yes** (all five arms) | Demo universe only | RNA-FM arms need a GPU in practice |

## Supplementary figures

| Figure | Subject | Deposited results | Analysis code | Reproduction verified | Constraints |
|---|---|---|---|---|---|
| S1 | Motif preferences | In the supplementary text | No | No | |
| S2 | Model architecture | Conceptual, none | Architecture is `berrnamap/model.py` | n/a | |
| S3 | Optimization robustness | Summary only | Training yes, the sweep no | No | |
| S4 | Sequence-similarity strata | Summary only | No | No | |

## Supplementary tables

| Table | Subject | Deposited results | Analysis code | Reproduction verified | Constraints |
|---|---|---|---|---|---|
| S1 | Panel enrichment | Yes | **Yes** | Demo universe only | |
| S2 | Conversion-channel validation | Yes | Pipeline emits the channels; the table does not | No | |
| S3 | Endogenous transfer | Yes | No | No | Endogenous catalogues |
| S4 | Endogenous catalogues | Yes | No | No | Third-party catalogues |
| S5 | Representation comparison | Yes | **Yes** (all five arms) | Demo universe only | |
| S6 | Model-free preferences | Yes | **Partial** (`berrnamap/baselines.py`) | Demo universe only | Structural half not included |
| S7 | Expression strata | Yes | No | No | Needs expression quantification |
| S8 | Functional and clinical consequences | Yes | No | No | COSMIC, OncoKB registration |
| S9 | Agreement with published hotspots | Yes | No | No | Published hotspot lists |
| S10 | Cross-construct transfer | Yes | No | No | Needs all fourteen constructs trained |
| S11 | Observed hotspot overlap | Yes | No | No | Needs the measured corpus |
| S12 | Datasets and constructs | Yes | **Yes** (`pipeline/sample_sheets/`) | **Yes**, against real accessions | |
| S13 | Premature-stop prediction | Yes | No | No | Needs codon annotation |
| S14 | Channel specificity | Yes | No | No | |
| S15 | Comparison with published models | Yes | No | No | Third-party released models |

## Reading the matrix honestly

**Code coverage is narrow.** Five of fifteen supplementary tables have their
code here, and two of eight main figures. The repository covers the model, the
feature pipeline, the training protocol, the panel metric and the corpus
definition. The comparative, transfer and consequence analyses are not here.

**Deposited coverage is near-complete.** Thirteen of fifteen supplementary
tables and five of eight main figures have their aggregate numbers in the Zenodo
archive, and those numbers are the published ones: of 1,098 decimal values
across the deposited files, 1,045 appear verbatim in the manuscript. Ten of the
files match at 100%. The exceptions are figure-level medians that the text never
prints, which the archive's own manifest already marks as summaries.

So the figures and tables can be rebuilt from the deposited aggregates without
re-running any analysis, and without this repository holding a single results
file. What cannot be done from the archive alone is recomputing those aggregates
from raw reads, which for most rows would need code that is not here.

**"Reproduction verified" is mostly no, deliberately.** Verifying a row means
re-running it on the measured corpus and recovering the published number. That
is roughly a terabyte of downloads and days of GPU time for the full fourteen
constructs, and it has not been done from this repository. What has been
verified is narrower and worth stating precisely:

- the sample sheets reproduce the reported corpus arithmetic exactly, against
  real SRA accessions
- the panel metric is bit-exact against the research implementation
- the k-mer and PWM baselines are bit-exact against the research implementation
- a research checkpoint loads and returns bit-identical predictions
- every arm trains and scores end to end on a simulated universe

That is evidence the machinery is faithful. It is not evidence that the
published numbers have been reproduced, and the two should not be confused.
