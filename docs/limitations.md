# Limitations

Properties of the method, not defects to be fixed before use.

**The model ranks; it does not measure.** A prediction is a susceptibility
score, not an expected editing rate. Panel enrichment is computed from observed
reads, and the model only decides which positions enter the panel.

**ADAR outputs are propensities.** TadA and APOBEC models regress the treated
rate as log(1 + 100r) under mean-squared error. ADAR models cannot, because
endogenous A-to-I editing
contributes to the treated rate on its own; they classify the clipped
treated-minus-control difference above 1% under focal loss. The result is an
ordering, not a calibrated probability, and is not on the same scale as TadA or
APOBEC scores.

**Coverage is a confounder.** Deeply sequenced positions are easier to call
edited, so every panel is reported next to a coverage-ranked control. The model
column alone is not interpretable.

**Mate overlap inflates coverage.** The default extraction engine does not
deduplicate overlapping mates, inflating depth at overlapping positions by about
1.7x on this corpus. In a ratio such as the editing index it largely cancels,
exactly so where both mates agree at a position and approximately where they do
not, since a discordant pair is counted twice on one side only. It does not
cancel in absolute depth. The pileup engine deduplicates; use it when absolute
coverage or exact ratios matter.

**Strandedness is a per-study setting.** The reported corpus was processed as
reverse-stranded, correct for the TruSeq dUTP protocols these studies used.
`pipeline/03_extract.py --strand` takes `reverse`, `forward` or `unstranded`. A
wrong setting is visible rather than silent: an ABE sample would show elevated
T-to-C instead of A-to-G.

**Coding sequence of the longest isoform only.** Following the editing-index
definition. Untranslated regions, introns and alternative isoforms are outside
the scored universe.

**Structure is predicted, not measured.** ViennaRNA minimum-free-energy
folding supplies both structural inputs: nine loop-geometry descriptors of the
target base, folded over the 201-nt window, and a 51x51 base-pair contact map
of the central +/-25 bases, folded over a 101-nt local window for cost. Neither
can represent pairing beyond the window it was folded over.

**The demo universe is simulated.** `examples/` generates editing rates from a
motif rule. No number derived from it appears in the paper, the arms are not
comparable on it, and its RNA-FM block is a stand-in carrying no pretrained
information.

**Reproduction from raw reads is not bit-exact.** Training is seeded and
deterministic for a fixed input, and saved parameters regenerate their
predictions exactly. Aligner version, index build and reference release shift
the alignments slightly, and those shifts propagate into coverage and rates.
Reproduced numbers should agree closely, not identically.

**The deposited values are the reported ones.** The Zenodo archive is built by
parsing the manuscript's tables, so it gives machine-readable access to the
published numbers rather than an independent recomputation. Recomputing means
running the pipeline.

**Optional analyses need licensed resources.** The cancer and pathogenicity
annotations draw on COSMIC and OncoKB, which require registration and cannot be
redistributed. They are not part of this release; every reported panel metric
runs from free sources alone. See [data_sources.md](data_sources.md).
