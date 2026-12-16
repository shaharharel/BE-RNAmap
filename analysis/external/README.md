# External model comparison

`score_rnaoffscan.py` scores a site table with RNAOffScan, the published
DNABERT-2 cytosine-editor classifier of Nakamae and colleagues, and is the
producer behind the external comparison in Supplementary Table S15.

```bash
python analysis/external/score_rnaoffscan.py --sites sites.parquet --out scored.parquet
```

Two things are worth knowing before reading its output.

Their released script emits argmax labels only. Ranking needs a continuous
score, so this keeps the positive-class margin, `logit[1] - logit[0]`, which is
monotone in the positive-class probability and so leaves their decision
boundary at margin 0 exactly where they put it. No threshold is changed.

The weights are loaded into the base repository's model class rather than
through `AutoModelForSequenceClassification`, because transformers 4.46 will not
route that call to DNABERT-2's remote code: its `config_class` does not match.
The architecture and the weights are theirs, unchanged.

## Dependencies

It needs `transformers` and `einops`, which are not in `environment.yml`: they
are required by nothing else here, and the models are fetched from the Hugging
Face Hub at the published model ids. Install them in the environment only if you
intend to run this comparison. The third-party models carry their own licence
terms.

## Implementation check

`harness_check.py` answers a different question: does RNAOffScan reproduce its
own published accuracy under this loading? Their test split is a random
partition of pooled windows and is not published, so it cannot be rerun. What
can be rebuilt is their label definition, on our data: a positive is a C-to-T
call in the treated arm, a negative a C-to-T call in the matched untreated arm,
a position meeting both is kept only as a negative, as their deduplication
does. Classes are balanced, their argmax decision is applied at margin 0, and
macro metrics follow `benchmarking/validation.py` in their repository. The call
threshold is ours, not theirs: they ran a variant caller and we have
per-position rates, so the check is repeated at 1%, 2% and 5% to show the
verdict does not turn on that choice.

```bash
RNAOFFSCAN_DATA=/path/to/inputs python analysis/external/harness_check.py
```

`harness_check.log` is the recorded output. On the two rat APOBEC1 constructs
the SNL model reaches 0.715 to 0.780 accuracy and 0.714 to 0.776 macro F1
against published figures of 0.726 and 0.725; STL reaches 0.612 to 0.670 F1
against a published 0.690, and the SNL-above-STL ordering holds in every cell.
BE4max-A3A is the consistent exception at 0.607 to 0.620: their training
contains no APOBEC3A, and a sequence-only model cannot be told which deaminase
it is scoring.

### Inputs

`RNAOFFSCAN_DATA` must hold `win_<construct>.parquet` (chrom, pos, cov_t,
rate_t, win_base) and `control/perpos_<construct>.parquet` (chrom, pos, cov_c,
rate_c) for the three constructs. Both sets are archived at

```
gs://ai-temp/be_score/rnaoffscan/
gs://ai-temp/be_score/rnaoffscan/control/
```

DNABERT-2 ships a Triton flash-attention kernel that does not compile against
Triton 3.x, which removed `tl.dot(trans_b=...)`. The script therefore disables
that kernel and lets the model take its own PyTorch attention path, which it
selects whenever Triton is unavailable. That path keeps fp32 where the Triton
one downcasts to fp16, and the two agree to the printed precision.

## Scoring the full universes

`harness_check.py` reproduces the published classification accuracy on balanced
sets. Scoring every eligible position of a construct, which is what Table S15
reports, is a separate and much larger job, driven by:

- `score_cuda2.py <windows.parquet> <out.parquet> <batch> <v1|v2>` -- scores one
  window table with either released checkpoint on CUDA. `score_cuda.py` is the
  earlier single-model variant.
- `run_v1.sh` -- the loop that produced the STL (`v1`) scores for the three
  cytidine constructs.

Both import `score_rnaoffscan.py` for the tokenizer, model loading and the
windowing convention, and both disable the Triton kernel for the reason given
above.

Inputs are `win_<construct>.parquet`; outputs are
`sc_v1_<construct>.parquet` and `sc_v2_<construct>.parquet`, carrying
`chrom, pos, cov_t, rate_t, oof_pred, rnaoffscan_v1|v2`. These scored tables are
the direct inputs to every Supplementary Table S15 point estimate and are
archived alongside the windows at `gs://ai-temp/be_score/rnaoffscan/`.
