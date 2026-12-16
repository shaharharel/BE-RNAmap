"""score_cuda2.py -- score a window table with either released RNAOffScan model on CUDA.

usage: score_cuda2.py <windows.parquet> <out.parquet> <batch> <v1|v2>

DNABERT-2's bundled triton flash-attention kernel calls tl.dot(..., trans_b=True), which
the triton shipped with torch 2.9 no longer accepts. bert_layers.py already falls back to a
pure PyTorch attention path when flash_attn_qkvpacked_func is None, and that is the same
path the MPS runs took, so scores stay comparable across machines.
"""
import os, sys, time
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score_rnaoffscan as S

if __name__ == "__main__":
    sites, out = sys.argv[1], sys.argv[2]
    bs = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
    key = sys.argv[4] if len(sys.argv) > 4 else "v2"
    import torch
    dev = torch.device("cuda")
    tok, mod = S.load(key, dev)
    dyn = sys.modules[type(mod).__module__]
    print(f"model {S.MODELS[key]} | flash kernel present: "
          f"{dyn.flash_attn_qkvpacked_func is not None}", flush=True)
    dyn.flash_attn_qkvpacked_func = None
    d = pd.read_parquet(sites)
    print(f"{len(d):,} sites on {torch.cuda.get_device_name(0)}", flush=True)
    t0 = time.time()
    d[f"rnaoffscan_{key}"] = S.score(d["win_base"].tolist(), tok, mod, dev, bs=bs)
    print(f"done in {(time.time()-t0)/60:.2f} min")
    d[[c for c in d.columns if c != "win_base"]].to_parquet(out, index=False)
    print("wrote", out)
