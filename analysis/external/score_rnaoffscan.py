"""score_rnaoffscan.py -- run RNAOffScan (Nakamae/Suzuki DNABERT-2 CBE classifier) over a
site table and write a continuous score per site.

Their released script only emits argmax labels. Ranking needs a continuous score, so we
keep the LABEL_1 margin, logit[1] - logit[0], which is monotone in the positive-class
softmax probability and so preserves their decision boundary at margin 0.

transformers 4.46 cannot route AutoModelForSequenceClassification to DNABERT-2's remote
code (config_class mismatch), so the class is pulled from the base repo's dynamic module
and the fine-tuned weights are loaded into it.
"""
from __future__ import annotations
import argparse, os, time
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoConfig
from transformers.dynamic_module_utils import get_class_from_dynamic_module

BASE = "zhihan1996/DNABERT-2-117M"
MODELS = {"v2": "KazukiNakamae/SNLmodel", "v1": "KazukiNakamae/STLmodel"}


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load(model_key, device):
    repo = MODELS[model_key]
    tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(repo, trust_remote_code=True)
    cls = get_class_from_dynamic_module("bert_layers.BertForSequenceClassification", BASE)
    mod = cls.from_pretrained(repo, config=cfg).to(device).eval()
    return tok, mod


@torch.no_grad()
def score(seqs, tok, mod, device, bs=512, log_every=50):
    out = np.empty(len(seqs), dtype=np.float32)
    t0 = time.time()
    for i in range(0, len(seqs), bs):
        chunk = seqs[i:i + bs]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True)
        r = mod(input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device))
        lg = (r.logits if hasattr(r, "logits") else r[0]).float().cpu().numpy()
        out[i:i + len(chunk)] = lg[:, 1] - lg[:, 0]
        b = i // bs
        if log_every and b % log_every == 0:
            done = i + len(chunk)
            el = time.time() - t0
            print(f"  {done:>9,}/{len(seqs):,}  {done/max(el,1e-9):8.0f} seq/s  "
                  f"eta {(len(seqs)-done)/max(done/max(el,1e-9),1e-9)/60:6.1f} min", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", required=True, help="parquet with a window column")
    ap.add_argument("--seq-col", default="win_base")
    ap.add_argument("--model", default="v2", choices=list(MODELS))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    d = pd.read_parquet(a.sites)
    if a.n:
        d = d.head(a.n)
    dev = pick_device(a.device)
    print(f"device {dev} | model {MODELS[a.model]} | {len(d):,} sites", flush=True)
    tok, mod = load(a.model, dev)
    t0 = time.time()
    d[f"rnaoffscan_{a.model}"] = score(d[a.seq_col].tolist(), tok, mod, dev, bs=a.bs)
    el = time.time() - t0
    print(f"done in {el/60:.2f} min ({len(d)/max(el,1e-9):.0f} seq/s)")
    keep = [c for c in d.columns if c != a.seq_col]
    d[keep].to_parquet(a.out, index=False)
    print(f"wrote {a.out}")
