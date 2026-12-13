# Supplementary table producers

The statistical analyses behind the supplementary tables, as they were written.
Paths that were fixed to one machine are environment variables or arguments;
nothing else is changed.

| Script | Table |
|---|---|
| `endo_panel14.py` | transfer of endogenous models to engineered editors |
| `kmer14_sweep.py` | model-free sequence-context and structural preferences |
| `characterization.py` | predictability across host-gene expression levels |
| `recovery_v2.py`, `external_at_listsize.py`, `common.py` | agreement with published hotspot lists |
| `transfer_oof_named.py`, `xferoof_filtered.py` | cross-construct prediction |
| `site_jaccard_pairs.py` | observed hotspot overlap between constructs |
| `stop_table5_full.py` | performance on stop-creating cytidine edits |
| `offchan_final.py` | specificity to the expected substitution |

`_lib.py` loads a per-position prediction table, attaches metadata and resolves
the reference and annotation files an analysis needs, reporting a named blocker
when one is absent rather than failing partway.

## Inputs

```
BERNAMAP_DATA   root holding the inputs; each script also takes its own variable
FASTA           hg38 reference FASTA with its .fai
REFGENE         UCSC refGene.txt for hg38
```

The per-script variables (`BE_ROOT`, `PREDS`, `ADAR_DIR`, `ADAR_FULL`, `OUT`)
default to directories under `BERNAMAP_DATA`. Every input is a scored universe
or a prediction table produced by the pipeline and training stages here; none is
committed.

`characterization.py` additionally needs expression values per host gene, and
the hotspot-agreement scripts need the published hotspot lists they are compared
against, which come from the studies that reported them.

## Licensed resources

`_lib.py` knows where COSMIC, OncoKB, ClinVar, AlphaMissense and gnomAD files
are expected, because the annotation analyses that are not part of this release
need them. None is redistributed, and nothing in this directory requires them:
the table producers here run from the reference genome and the pipeline's own
outputs. See `docs/data_sources.md`.
