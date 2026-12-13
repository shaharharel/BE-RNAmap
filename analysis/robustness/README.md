# Robustness analyses

The producers behind Supplementary Figures S3 and S4, as they were written and
run. Paths that were fixed to one machine are now environment variables;
nothing else is changed.

| Script | Produces |
|---|---|
| `epoch_curve.py` | S3A, per-epoch train and held-out curves over 30 epochs |
| `hp_table.py` | S3B, the epoch-20 numbers for each finished sweep cell |
| `nn_7_rnafm.py` | S4A, on the two development constructs |
| `nn_10_all.py` | S4A, on the eleven constructs with a local feature store |
| `nn_11_adar.py` | S4A, on the three ADAR constructs, shards streamed one at a time |

## These do not run from a clean clone

They read the feature store the original runs wrote, whose layout this
repository's pipeline does not reproduce, and `epoch_curve.py` imports the
published trunk, loader and `enrich()` from the original training module rather
than reimplementing them. Each refuses to start, with an explanation, when the
directory it needs is not set:

```
PH=/path/to/original/training/module   epoch_curve.py
STORE=/path/to/feature/store           nn_7_rnafm.py, nn_10_all.py
BERNAMAP_SHARD_URI=object-store-prefix nn_11_adar.py
WORK=/path/to/write/results            all of them
```

They are here because the analyses they define are otherwise described only in
prose. Rewriting them against this repository's data layout would mean
substituting a new implementation for the one that produced the published
numbers, so they are kept as they are.

## What they check on themselves

`epoch_curve.py` holds everything that defines the fit identical to the
published run and consumes the random stream in the same order, so epoch 20
should reproduce the published result. It prints that comparison, which is the
correctness gate on the whole script.

`nn_10_all.py` and `nn_11_adar.py` refuse to report a construct whose pooled
AUROC does not match its published value, because the same store also holds
later re-runs that are not the published predictions. Nothing is retrained for
S4: the published out-of-fold predictions are re-binned by similarity.

## Not included

S4 panel B, the 13-mer containment measure, had its own producer. It is
referenced from `nn_7_rnafm.py` as the first of the two measures and is not in
this repository, in the research repository, on any machine used for the work,
or anywhere in either repository's history. It has not been reconstructed: a
new implementation would not be the one that produced the published panel. See
the limitations document.
