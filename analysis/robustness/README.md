# Robustness analyses

The producers behind the optimization and sequence-similarity robustness
figures. Paths that were fixed to one machine are environment variables;
nothing else is changed.

| Script | Produces |
|---|---|
| `epoch_curve.py` | per-epoch train and held-out curves over 30 epochs |
| `hp_table.py` | the epoch-20 numbers for each sweep cell |
| `cds_sequences.py` | per-gene CDS sequences, the input to the k-mer sketches |
| `kmer_similarity.py` | k-mer sketching and containment, and the two-construct run |
| `coverage_matching.py` | the coverage-decile matching used inside every similarity bin |
| `rnafm_similarity.py` | RNA-FM similarity, the eleven non-ADAR constructs |
| `rnafm_similarity_adar.py` | RNA-FM similarity, the three ADAR constructs |
| `kmer_similarity_all.py` | 13-mer containment similarity, all fourteen constructs |

The two figures are drawn by `figures/fig_s3.py` and `figures/fig_s4.py`.

## Inputs

Every one of these reads the per-construct scored universe: a directory of
`meta_*.parquet` shards carrying `chrom`, `pos`, `gene`, `cov_t` and `rate_t`,
alongside the published out-of-fold prediction parquet for that construct. The
RNA-FM scripts additionally read the stored `rnafm_*` shards, of which they use
only the first 640 columns, the edited-base block.

| Variable | What it points at |
|---|---|
| `STORE` | the directory of per-construct universes, one subdirectory each |
| `BERNAMAP_SHARD_URI` | an object-store prefix holding the same shards, for `rnafm_similarity_adar.py`, which streams them one at a time because the three ADAR universes do not fit on disk together |
| `PH` | the training module, for `epoch_curve.py`, which imports the published trunk, loader and `enrich()` from it rather than reimplementing them |
| `WORK` | where results are written |
| `BERNAMAP_REPO` | the checkout, for the two scripts that resolve reference files relative to it |
| `FASTA`, `REFGENE` | hg38 and refGene, for `cds_sequences.py`, which extracts CDS sequence |

Each script refuses to start, with an explanation, when a directory it needs is
unset.

## Order

`cds_sequences.py` builds the per-gene CDS set once; the k-mer sketches depend only
on the CDS, not on the construct, so `kmer_similarity.py` and `kmer_similarity_all.py`
reuse them. `coverage_matching.py` defines the coverage matching that
`kmer_similarity_all.py` folds in. The RNA-FM scripts are independent of all four.

## What they check on themselves

`epoch_curve.py` holds everything that defines the fit identical to the
published run and consumes the random stream in the same order, so epoch 20
reproduces the published result. It prints that comparison, which is the
correctness gate on the whole script.

Every similarity script refuses to report a construct whose pooled AUROC does
not match its published value, because the same store also holds later re-runs
that are not the published predictions. Nothing is retrained: the published
out-of-fold predictions are re-binned by similarity.

## The two measures

RNA-FM similarity is computed in the model's own representation: that block is
one of the six tokens the trunk consumes, so binning on it partly bins on a
feature the model uses. It is the conservative choice for asking whether
performance depends on similarity, and a poor one for asking whether the result
is homology. Canonical 13-mer containment is raw sequence and shares nothing
with the model. They answer different questions and are reported side by side.
