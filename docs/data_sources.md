# Data sources

Nothing in this repository redistributes third-party data. Everything is fetched
from its origin at run time.

## Sequencing data

All nine BioProjects are public at the NCBI Sequence Read Archive. The runs each
construct uses, and their assignment to treated or control, are in
`pipeline/sample_sheets/`. `datasets.csv` lists the fourteen reported
constructs.

### How the sheets were established

Five of the nine sheets were carried over from the analysis that produced the
published results. The remaining four were reconstructed for this release from
SRA run metadata and GEO sample titles, because no sheet for them survived in a
form that could be published:

| BioProject | Basis | Strength |
|---|---|---|
| PRJNA1086170 | GEO titles `ABE8e_rep1-3` against `NC_rep1-3` | Named one-to-one, 3 of 3 |
| PRJNA1393754 | `MCP-ADAR1d NT` against `SYFP2_1` | Named one-to-one, 1 of 1 |
| PRJNA414340 | `REPAIRv1 non-targeting Biorep1` against `EGFP ctrl Biorep1` | Named one-to-one, 1 of 1 |
| PRJNA1112529 | Condition inferred from titles; 3 treated against 4 control | Consistent, but not a one-to-one name match |

As a check on the whole corpus rather than on any one sheet, the sheets
reproduce the reported library arithmetic exactly: 52 treated and 43 distinct
untreated libraries, 95 runs, and 118 rows once controls shared between
constructs are counted per construct. `tests/test_datasets.py` asserts this,
along with invariants such as no run appearing as both treated and control.

Counts agreeing does not by itself prove every individual assignment, and for
PRJNA1112529 the title evidence is weaker than for the other three. Anyone
rebuilding that construct should confirm the assignment against the BioProject
before relying on it.

| BioProject | Constructs | Deaminase class |
|---|---|---|
| PRJNA498063 | BE3 | CBE |
| PRJNA565401 | ABEmax, miniABEmax-V82G | ABE |
| PRJNA660112 | ABEmax, BE4max, BE4max-A3A(Y130F) | ABE, CBE |
| PRJNA660634 | ABEmax-E59A/V106W | ABE |
| PRJNA811343 | ABE8e, ABE9, ABE9.1 | ABE |
| PRJNA1086170 | ABE8e | ABE |
| PRJNA414340 | REPAIRv1 | ADAR |
| PRJNA1112529 | ADAR2DD-E488Q | ADAR |
| PRJNA1393754 | MCP-ADAR1dd | ADAR |

Controls are frequently shared: one set of untreated libraries can serve every
construct in a study. Those runs therefore appear once per construct in the
sample sheets, which is why control rows sum to more than the number of distinct
untreated runs. Across the corpus: 52 treated and 43 distinct untreated
libraries, 95 runs in total, appearing as 118 sheet rows.

## Reference data, fetched automatically

`pipeline/fetch_reference.sh` downloads all of these from UCSC. They are free
and carry no access conditions.

| Resource | Used for |
|---|---|
| hg38 genome | alignment, sequence windows |
| refGene | coding sequence of the longest isoform per gene |
| snp151Common | masking common SNPs that mimic edits |
| RepeatMasker SINE and Alu | masking endogenous ADAR substrate |

A STAR index is built locally from the genome; it is not downloaded.

## Resources you must obtain yourself

These gate optional analyses only. The pipeline, the model and every reported
panel metric run without them.

| Resource | Condition | What it gates |
|---|---|---|
| COSMIC | registration, no redistribution | cancer-gene annotation |
| OncoKB | licence for some uses | oncogene and tumour-suppressor annotation |

Analyses that need them fail with a message naming the file to place and where.
They are never fetched automatically, and nothing in this repository embeds
their content.

## Free resources used by optional analyses

ClinVar, gnomAD and AlphaMissense are free but large, and are fetched by the
analyses that need them rather than by `fetch_reference.sh`.

## Model weights

RNA-FM is a third-party pretrained encoder, installed as the `rna-fm` package
and downloaded by it on first use. BE-RNAmap's own trained parameters are not
distributed with this release; see the README.
