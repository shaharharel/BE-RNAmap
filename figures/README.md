# Figure producers

The scripts that drew the figures in the paper. They read aggregated results
and write PDFs; both directories come from the environment, and neither the
inputs nor the PDFs are committed here.

```bash
export BERNAMAP_FIGURE_DATA=/path/to/aggregated/inputs
export BERNAMAP_FIGURE_OUT=/path/to/write/pdfs
python figures/fig_abl14.py
```

| Script | Figure |
|---|---|
| `fig2_enrichment.py` | Figure 2 |
| `fig3_ladder.py` | Figure 3 |
| `fig_recurrence_hero.py` | Figure 4 |
| `fig_endo14.py` | Figure 5 |
| `fig5_hotspot_panel.py` | Figure 6 |
| `fig7_options.py` | Figure 7 |
| `fig_abl14.py` | Figure 8 |
| `build_motif_figure.py` | Supplementary Figure S1 |
| `fig_s3.py` | Supplementary Figure S3 |
| `fig_s4.py` | Supplementary Figure S4 |

`figstyle.py`, `abl_common.py`, `fig_ablation_main.py`, `construct_filter.py`
and `fig_deliverable_constructs.py` are shared by several of them.

Figure 1 and Supplementary Figure S2 are not here. Both are conceptual
schematics with no underlying data: they illustrate the workflow and the model
architecture rather than plotting a result, and neither is produced by code.
The deposit records them the same way, so `berrnamap.aggregates` raises
`conceptual_no_underlying_data` for them:

```python
agg.status("Figure 1")                   # 'conceptual_no_underlying_data'
agg.status("Supplementary Figure S2")    # 'conceptual_no_underlying_data'
agg.figure(1)                            # raises KeyError, naming that status
```

`fig_s3.py` reads the per-epoch curve JSONs from `--curves`; `fig_s4.py` reads
the similarity bins from `--rnafm` and, for the second panel, `--kmer`. Both
are produced by `analysis/robustness/`.

## Inputs

Each script names the files it reads, as keys under `BERNAMAP_FIGURE_DATA`. They
are per-construct aggregates: bootstrap intervals, panel summaries, per-arm
enrichment and AUROC. They are the output of the pipeline and training stages in
this repository, not separate data.

The aggregate values the paper reports are also deposited at
[doi:10.5281/zenodo.25137527](https://doi.org/10.5281/zenodo.25137527), but the
deposit is organised per figure and per table rather than in the layout these
scripts read, so it is not a drop-in `BERNAMAP_FIGURE_DATA`.

## The arm key

Stored artifacts index the full model under the key `deaminaformer`. The key is
part of those data files and is left alone; every printed label says BE-RNAmap.

## Notes

`fig2_enrichment.py` stops when a construct lacks its canonical control run,
since the panel's constructs would not be comparable. Pass `--canon-dir` at the
scored universes.

Output PDFs will not be byte-identical to the published ones: font embedding
differs between matplotlib builds. `environment.yml` pins the version used.
