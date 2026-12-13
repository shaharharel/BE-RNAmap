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

## State against the submission manuscript

Read this before relying on it. The harness was written against an earlier
arrangement of the paper's tables, and the tables have since been renumbered,
moved into the supplement and converted to `longtable`. The environment pattern
is fixed here, so the parser finds the tables again, but several parsers expect
a row structure the tables no longer have.

Against the current manuscript it covers the premature-stop ablation and the
specificity block. Every other target is reported under `unavailable`, with the
reason, by `manuscript_targets.py`. A parser that finds its table but matches no
row is reported as a gap too, so the harness cannot report a clean run over zero
cells.

Those parsers have not been re-pointed at the current tables. Re-pointing
`tab:ablate` at `tab:ablate14`, for instance, would aim a parser at a table with
different arms and different columns, which is not a path fix but a new
analysis, and it would be read as reproduction while being nothing of the kind.

## What it needs that is not here

`check.py`, `infer.py` and `tables/` read regenerated values and saved
parameters. Neither results files nor checkpoints are committed in this
repository, so those tools run only against outputs you have produced. They are
included because they define how the comparison was made, cell by cell and with
which tolerance, which is otherwise recorded nowhere.

## Not included

The analysis modules under the research repository's `reproduce/analyses/`,
which cover consequence, pathogenicity and cancer-driver annotation, are held
back pending release review. Three of the gaps above, and the tooling that
checked them, belong to that set.
