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

`MS_ROOT` is required: the manuscript is never guessed at. The parser lists the
targets it read and, under `unavailable`, any whose table it did not find or
whose rows did not match.

## Coverage

Each parser is tied to the layout of the table it reads, so a table that has
been restructured reports as unavailable until its parser is updated. Against
the submitted manuscript the harness parses two target groups, the
stop-creating-edit table and the specificity values, and reports seven as
unavailable: the panel, translation, ablation, characterization, consequence,
pathogenicity and cancer tables. Run `manuscript_targets.py` to see the current
state for your copy of the manuscript; a check that reports no gaps has
compared only the targets it could parse.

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
parameters, which you produce with the pipeline and training stages; neither is
committed here.
