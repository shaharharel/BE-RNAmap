# Robustness analyses

The producers behind the optimization and sequence-similarity robustness
figures. Paths that were fixed to one machine are environment variables;
nothing else is changed.

| Script | Produces |
|---|---|
| `epoch_curve.py` | per-epoch train and held-out curves over 30 epochs |
| `hp_table.py` | the epoch-20 numbers for each sweep cell |
| `nn_7_rnafm.py` | similarity stratification, two development constructs |
| `nn_10_all.py` | similarity stratification, the eleven non-ADAR constructs |
| `nn_11_adar.py` | similarity stratification, the three ADAR constructs |

## Running them

Each reads the feature store written by the scoring runs, and `epoch_curve.py`
imports the published trunk, loader and `enrich()` from the training driver
rather than reimplementing them. Each refuses to start, with an explanation,
when the directory it needs is unset.

```
PH=/path/to/training/module            epoch_curve.py
STORE=/path/to/feature/store           nn_7_rnafm.py, nn_10_all.py
BERNAMAP_SHARD_URI=object-store-prefix nn_11_adar.py
WORK=/path/to/write/results            all of them
```

## What they check on themselves

`epoch_curve.py` holds everything that defines the fit identical to the
published run and consumes the random stream in the same order, so epoch 20
reproduces the published result. It prints that comparison, which is the
correctness gate on the whole script.

`nn_10_all.py` and `nn_11_adar.py` refuse to report a construct whose pooled
AUROC does not match its published value, because the same store also holds
later re-runs that are not the published predictions. Nothing is retrained:
the published out-of-fold predictions are re-binned by similarity.
