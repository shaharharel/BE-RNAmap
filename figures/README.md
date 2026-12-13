# Figure producers

The scripts that drew the figures in the paper, unchanged except for paths and
the model's name.

They read aggregated results and write PDFs. Neither is in this repository: no
results file is committed here, and the figures themselves belong to the paper.
Both directories come from the environment.

```bash
export BERNAMAP_FIGURE_DATA=/path/to/aggregated/inputs
export BERNAMAP_FIGURE_OUT=/path/to/write/pdfs
python figures/fig_abl14.py
```

| Script | Figure |
|---|---|
| `fig1_schematic.py` | Figure 1 |
| `fig2_enrichment.py` | Figure 2 |
| `fig3_ladder.py` | Figure 3 |
| `fig_recurrence_hero.py` | Figure 4 |
| `fig_endo14.py` | Figure 5 |
| `fig5_hotspot_panel.py` | Figure 6 |
| `fig7_options.py` | Figure 7 |
| `fig_abl14.py` | Figure 8 |
| `build_motif_figure.py` | Supplementary Figure S1 |
| `plot_architecture.py` | Supplementary Figure S2 |
| `fig_s3.py` | Supplementary Figure S3 |
| `fig_s4.py` | Supplementary Figure S4 |

`figstyle.py`, `abl_common.py`, `fig_ablation_main.py`, `construct_filter.py`
and `fig_deliverable_constructs.py` are shared by several of them.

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

Stored artifacts index the full model as `deaminaformer`, the name it had while
the results were produced. The key is part of those files, so it is left alone;
every printed label says BE-RNAmap.

## Rebuilding

`fig_abl14.py` and `fig_endo14.py` were rebuilt from these copies and compared
with the PDFs in the paper: every text element, including every number and
label, matches. The files are not byte-identical, which is font embedding
rather than content.

`fig2_enrichment.py` refuses to draw when a construct lacks its canonical
control run, rather than drawing a panel whose constructs are not comparable.
That refusal is deliberate; pass `--canon-dir` at the scored universes.
