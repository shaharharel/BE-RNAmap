#!/usr/bin/env python3
"""infer.py -- Tier-1 reproduction primitive: DETERMINISTIC seeded forward pass from PUBLISHED
PARAMS (checkpoints) + SHARED PROCESSED DATA -> regenerate the OOF prediction artifacts that
reproduce/tables/assemble.py consumes. NO training.

Because the RNA-FM / ViennaRNA features are precomputed (the PROCESSED-DATA bundle), inference is a
small head and runs on CPU by default (torch, no GPU).

Two feature sources:
  --source adar            reproduce/_data/adar_exo_sites.parquet + adar_exo_sites_motif.npy (84)
                           + adar_exo_struct.npy (10)  -> arm 'adar_ms' (MLP 94).  This is the
                           SELF-CONTAINED, CPU-in-minutes proof bundle committed for the loop test.
  --source uni:<dir>       a processed universe subsample dir (rnafm.npy/hand.npy/contact.npy +
                           meta.npz, the ablate_mlp.py format) for the production arms
                           motif / rnafm / struct / deaminaformer.

Sub-commands:
  make-proof-ckpt          train the ADAR proof checkpoint (seed 0, 5-fold OOF) AND save params, then
                           immediately re-infer from the saved params and assert the reproduced OOF is
                           bit-identical -> closes the train->save->infer loop on real data, on CPU.
  infer                    load params from --ckpt, regenerate OOF, write --out parquet (+ metrics).

Outputs go under reproduce/out/ or reproduce/checkpoints/ -- never under experiments/.
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
import bernamap as DF   # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

DATA = os.path.join(HERE, "_data")
OUT = os.path.join(HERE, "out")
CKPT = os.path.join(HERE, "checkpoints")


# ----------------------------------------------------------------- feature sources
def load_adar():
    """The committed ADAR endogenous-site proof bundle: 94d features + binary label + ER rate + gene."""
    sites = pd.read_parquet(os.path.join(DATA, "adar_exo_sites.parquet"))
    motif = np.load(os.path.join(DATA, "adar_exo_sites_motif.npy")).astype(np.float32)   # (N,84)
    struct = np.load(os.path.join(DATA, "adar_exo_struct.npy")).astype(np.float32)        # (N,10)
    X = np.concatenate([motif, struct], axis=1)                                           # (N,94)
    rate = sites["ER"].values.astype(np.float32)
    ybin = sites["label"].values.astype(np.int64)
    gene = sites["gene"].astype(str).values
    import torch
    def get_inputs(idx, dev):
        return (torch.from_numpy(X[idx]).to(dev),)
    return dict(arm="adar_ms", get_inputs=get_inputs, n=len(sites),
                rate=rate, ybin=ybin, gene=gene,
                cov=np.ones(len(sites), np.float32),  # ADAR endo bundle has no coverage -> uniform
                chrom=sites["chrom"].astype(str).values, pos=sites["pos"].values.astype(np.int64))


def load_uni(subdir, arm):
    """Production arms from a processed universe subsample dir (ablate_mlp.py memmap format)."""
    import torch
    m = np.load(os.path.join(subdir, "meta.npz"), allow_pickle=True)
    w = int(m["n_valid"]) if "n_valid" in m else len(m["rate_t"])
    RN = np.load(os.path.join(subdir, "rnafm.npy"), mmap_mode="r")[:w]
    HD = np.load(os.path.join(subdir, "hand.npy"), mmap_mode="r")[:w]
    CON = np.load(os.path.join(subdir, "contact.npy"), mmap_mode="r")[:w]
    rate = m["rate_t"][:w].astype(np.float32); cov = m["cov_t"][:w].astype(np.float32)
    gene = m["gene"][:w].astype(str)

    def get_inputs(idx, dev):
        def t(a): return torch.from_numpy(np.asarray(a)).to(dev)
        if arm == "motif":         return (t(HD[idx][:, :84].astype(np.float32)),)
        if arm == "rnafm":         return (t(RN[idx][:, -640:].astype(np.float32)),)
        if arm == "struct":        return (t(CON[idx].astype(np.float32)), t(HD[idx][:, 84:93].astype(np.float32)))
        if arm == "deaminaformer": return (t(RN[idx].astype(np.float32)), t(HD[idx].astype(np.float32)), t(CON[idx].astype(np.float32)))
        raise ValueError(arm)
    return dict(arm=arm, get_inputs=get_inputs, n=w, rate=rate, cov=cov, gene=gene, ybin=None,
                chrom=None, pos=None)


def get_source(source, arm):
    if source == "adar":
        return load_adar()
    if source.startswith("uni:"):
        return load_uni(source[4:], arm)
    raise ValueError(f"unknown --source {source}")


# ----------------------------------------------------------------- write preds
def write_preds(out_path, oof, src):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    d = {"oof": oof.astype(np.float32), "rate_t": src["rate"].astype(np.float32),
         "cov_t": src["cov"].astype(np.float32), "gene": src["gene"]}
    if src.get("chrom") is not None:
        d["chrom"] = src["chrom"]; d["pos"] = src["pos"]
    pd.DataFrame(d).to_parquet(out_path)
    return out_path


def report_auroc(oof, src):
    y = src["ybin"] if src.get("ybin") is not None else (src["rate"] > DF.EDIT_THR).astype(int)
    if 0 < y.sum() < len(y):
        return float(roc_auc_score(y, oof))
    return float("nan")


# ----------------------------------------------------------------- commands
def cmd_make_proof(a):
    src = get_source("adar", "adar_ms")
    ck = os.path.join(CKPT, "adar_ms")
    t0 = time.time()
    print(f"[proof] TRAIN seed-0 5-fold OOF -> save params  (N={src['n']:,}, arm=adar_ms, CPU)", flush=True)
    oof_train = DF.fit_and_save("adar_ms", src["get_inputs"], src["n"], src["rate"], src["gene"],
                                ck, ybin=src["ybin"], seed=0, epochs=a.epochs, bs=a.bs, device="cpu")
    au_train = report_auroc(oof_train, src)
    print(f"[proof] trained OOF AUROC={au_train:.4f}  ({time.time()-t0:.0f}s); params -> {ck}", flush=True)

    print("[proof] INFER from saved params (no training) -> reproduce OOF", flush=True)
    oof_infer = DF.infer_from_ckpt("adar_ms", src["get_inputs"], src["n"], src["rate"], src["gene"],
                                   ck, ybin=src["ybin"], device="cpu")
    au_infer = report_auroc(oof_infer, src)
    maxdiff = float(np.max(np.abs(oof_train - oof_infer)))
    print(f"[proof] infer OOF AUROC={au_infer:.4f}  max|train-infer|={maxdiff:.2e}", flush=True)

    out = write_preds(os.path.join(OUT, "infer_adar_ms_oofpred.parquet"), oof_infer, src)
    res = {"arm": "adar_ms", "source": "adar", "n": src["n"], "epochs": a.epochs,
           "auroc_trained": round(au_train, 4), "auroc_infer": round(au_infer, 4),
           "max_abs_train_minus_infer": maxdiff, "preds": os.path.relpath(out, HERE)}
    json.dump(res, open(os.path.join(OUT, "infer_proof.json"), "w"), indent=2)
    ok = maxdiff < 1e-5 and abs(au_train - au_infer) < 1e-4
    print(f"[proof] LOOP {'CLOSED' if ok else 'FAILED'}: infer reproduces the saved-param OOF "
          f"(tol max|Δ|<1e-5). -> reproduce/out/infer_proof.json", flush=True)
    return 0 if ok else 1


def cmd_train(a):
    """Produce the PARAMS bundle: seed-0 5-fold OOF training that SAVES per-fold checkpoints (+ config).
    Also writes the OOF pred parquet so it doubles as the Tier-2 retrain artifact. GPU-friendly."""
    src = get_source(a.source, a.arm)
    t0 = time.time()
    print(f"[train] arm={a.arm} N={src['n']:,} -> save params to {a.ckpt} (device={a.device})", flush=True)
    oof = DF.fit_and_save(a.arm, src["get_inputs"], src["n"], src["rate"], src["gene"],
                          a.ckpt, ybin=src.get("ybin"), seed=0, epochs=a.epochs, bs=a.bs, device=a.device)
    if a.out:
        write_preds(a.out, oof, src)
    au = report_auroc(oof, src)
    print(f"[train] done AUROC={au:.4f} ({time.time()-t0:.0f}s); params -> {a.ckpt}"
          + (f", preds -> {a.out}" if a.out else ""), flush=True)
    return 0


def cmd_infer(a):
    src = get_source(a.source, a.arm)
    oof = DF.infer_from_ckpt(a.arm, src["get_inputs"], src["n"], src["rate"], src["gene"],
                             a.ckpt, ybin=src.get("ybin"), device=a.device)
    out = write_preds(a.out, oof, src)
    au = report_auroc(oof, src)
    print(f"[infer] arm={a.arm} N={src['n']:,} AUROC={au:.4f} -> {out}", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("make-proof-ckpt", help="train+save the ADAR proof checkpoint, then verify infer reproduces it")
    p1.add_argument("--epochs", type=int, default=12); p1.add_argument("--bs", type=int, default=4096)
    p1.set_defaults(fn=cmd_make_proof)
    pt = sub.add_parser("train", help="seed-0 5-fold OOF training that SAVES per-fold checkpoints (PARAMS bundle)")
    pt.add_argument("--arm", required=True, choices=list(DF.ARMS))
    pt.add_argument("--source", required=True); pt.add_argument("--ckpt", required=True)
    pt.add_argument("--out", default=None); pt.add_argument("--epochs", type=int, default=15)
    pt.add_argument("--bs", type=int, default=12288); pt.add_argument("--device", default="cpu")
    pt.set_defaults(fn=cmd_train)
    p2 = sub.add_parser("infer", help="load params + processed data -> regenerate OOF preds (no training)")
    p2.add_argument("--arm", required=True, choices=list(DF.ARMS))
    p2.add_argument("--ckpt", required=True); p2.add_argument("--source", required=True)
    p2.add_argument("--out", required=True); p2.add_argument("--device", default="cpu")
    p2.set_defaults(fn=cmd_infer)
    a = ap.parse_args()
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
