# Reproduction harness

The harness that diffs regenerated numbers against the manuscript. It holds no
numbers of its own: `manuscript_targets.py` parses the targets out of the
paper's LaTeX, so editing the paper re-targets the check and there is no second
copy to keep in step.

```bash
export MS_ROOT=/path/to/manuscript/sections
python reproduce/manuscript_targets.py            # print the parsed targets
python reproduce/manuscript_targets.py --json t.json
```

The manuscript source is given explicitly rather than guessed at, so the check
cannot be run against a copy other than the one intended. The parser reports
which targets it read and, under `unavailable`, any whose table it did not find
or whose rows did not match, so a run over zero cells cannot be mistaken for a
clean one.

| File | Role |
|---|---|
| `manuscript_targets.py` | parses the target values out of the manuscript |
| `check.py` | diffs regenerated values against them, per cell, with per-table tolerances |
| `tables/assemble.py` | collects regenerated values into the JSON `check.py` reads |
| `tables/metrics.py` | the metric definitions used when assembling |
| `tables/control_rescore.py` | the control-panel columns |
| `infer.py` | scores saved parameters without retraining |
| `lib/bernamap.py` | self-contained model with seeded train and infer |
| `lib/validate_labels.py` | label sanity checks on a prediction table |

`check.py`, `infer.py` and `tables/` read regenerated values and saved
parameters. Neither results files nor checkpoints are committed here, so they
run against outputs you have produced. They define how each comparison is made,
cell by cell and with which tolerance.
