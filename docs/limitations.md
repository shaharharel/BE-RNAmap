# Limitations

What this model and this pipeline do not do, and where their numbers should be
read with care. These are properties of the method, not bugs to be fixed before
use.

## The model ranks; it does not measure

A prediction is a susceptibility score, not an expected editing rate. Panel
enrichment is computed from observed reads alone, and the model's only role is
to decide which positions enter the panel. A panel's enrichment therefore says
how good the ordering is, and says nothing about the editing rate of a position
nobody sequenced.

## ADAR predictions are propensities, not probabilities

TadA and APOBEC models regress the transformed treated editing rate. ADAR models
cannot: endogenous A-to-I editing contributes to the treated rate on its own, so
the signal is not attributable to the introduced editor. Those models instead
classify the clipped treated-minus-control difference above 1%, under focal
loss. The output is an ordering, not a calibrated probability, and ADAR scores
are not on the same scale as TadA or APOBEC scores.

## Coverage is a confounder, and is reported as one

Deeply sequenced positions are easier to call edited. Every panel is therefore
reported next to a coverage-ranked control: if ranking by read depth alone
achieves the same enrichment, the model has added nothing. Read the two columns
together; the model column alone is not interpretable.

## Mate overlap inflates coverage

The default extraction engine, `count_coverage`, does not deduplicate
overlapping mates, so a position covered by both mates of a fragment is counted
twice. On this corpus that inflates coverage at overlapping positions by about
1.7x. It cancels in the editing index and in any treated-to-control ratio, both
of which are ratios of affected quantities, but it does not cancel in absolute
depth. The pileup engine deduplicates and is the one to use when absolute
coverage matters.

## Library strandedness is a per-study setting

The reported corpus was processed as reverse-stranded, which is correct for the
TruSeq dUTP protocols these studies used. `pipeline/03_extract.py --strand` takes
`reverse`, `forward` or `unstranded`, and a new study should be processed with
the setting its protocol implies. A wrong setting is visible rather than silent:
an ABE sample would show elevated T-to-C instead of A-to-G.

## Coding sequence of the longest isoform only

Positions are taken from the CDS of the longest isoform per gene, following the
editing-index definition. Untranslated regions, introns and alternative isoforms
are outside the scored universe, so an off-target in a UTR is neither predicted
nor counted.

## Structure is predicted, not measured

Loop geometry and contact maps come from ViennaRNA folding of the local window,
not from probing data. They are a computational prior on structure. Folding is
done over a 101-nt local window for cost, which cannot represent long-range
pairing beyond that window.

## Simulated demo data

`examples/` generates a simulated universe so the machinery can be exercised
without a genome download. Its editing rates come from a motif rule, not from
sequencing. No number derived from it appears in the paper, the arms are not
comparable on it, and its RNA-FM block is a stand-in carrying no pretrained
information.

## Reproduction is not bit-exact from raw reads

Training is seeded and deterministic on CPU for a fixed input, and saved
parameters regenerate their predictions exactly. The full path from reads is
not bit-exact: aligner version, index build and reference release all shift the
alignments slightly, and those shifts propagate into coverage and rates.
Reproduced numbers should agree closely, not identically.

## Optional analyses need licensed resources

The cancer and pathogenicity annotations draw on COSMIC and OncoKB, which
require registration and cannot be redistributed. Those analyses are optional
and are skipped by default. The pipeline and every reported panel metric run
from free sources alone; see [data_sources.md](data_sources.md).

## The deposited values are a transcription, not a recomputation

Every number in the Zenodo deposit is parsed out of the manuscript's own tables
by `analysis/build_aggregate_tables.py`, and `analysis/validate_aggregates.py`
compares each one with the LaTeX cell it came from. That guarantees the deposit
and the paper agree, and it guarantees nothing about whether either is
reproducible. Rebuilding a table from the deposit is a formatting step. Only
running the pipeline and training recomputes a result.

## One supplementary panel has no surviving producer

Supplementary Figure S4 reports two measures of train-to-test similarity. The
producers for panel A are in `analysis/robustness/`. The producer for panel B,
the 13-mer containment measure, is not: it is absent from both repositories,
from their full history, and from every machine used for the work. Its method
is described in the supplement and its headline value is deposited, but the
per-dataset values behind the panel survive only as the plotted markers in the
figure. It has not been rewritten, because a new implementation would not be
the one that produced the published panel.
