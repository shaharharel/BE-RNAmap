# External model comparison

`score_rnaoffscan.py` scores a site table with RNAOffScan, the published
DNABERT-2 cytosine-editor classifier of Nakamae and colleagues, and is the
producer behind the external comparison in Supplementary Table S15.

```bash
python analysis/external/score_rnaoffscan.py --sites sites.parquet --out scored.parquet
```

It takes no hardcoded paths. Two things about it are worth knowing before
reading its output.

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
