#!/usr/bin/env python
"""epoch_curve.py -- per-epoch train/test curves for the PUBLISHED main experiment (attn2L trunk).

WHY THIS EXISTS. The published runs trained a fixed 20-epoch budget and saved only the final
numbers, so there is no record of what the held-out metric was doing across epochs. We cannot
say whether 20 was a good choice, nor what the enrichment-optimal epoch is, without this.

WHAT IS HELD IDENTICAL TO THE PUBLISHED RUN. Everything that defines the fit is imported from
oof_universe_gated rather than re-implemented: the feature loader, the AttnNet trunk, the enrich()
definition, SEED. The fold loop and the train-cap balanced subsampling are copied line for line,
including the same np.random.default_rng(SEED) draw order, so fold membership and training rows
are the same rows the published model saw. Epochs 1..20 are the same optimiser steps a 20-epoch
run takes, because the RNG stream is consumed sequentially and the epoch count does not change
earlier draws. Epoch 20 should therefore reproduce the published JSON; that check is printed and
is the correctness gate on this whole script.

WHAT IS ADDED. After every epoch we record, without ever letting it influence training:
  train side   loss, AUROC, enrichment@0.1% on the capped training fold being fitted
  test side    loss, AUROC, enrichment@0.1% on that fold's FULL held-out-gene test rows
  pooled       the complete out-of-fold vector at that epoch over the whole universe, scored with
               the published enrich(), which is the only number directly comparable to Table S1

READ THE TRAIN CURVE WITH CARE. The training fold is a class-balanced subsample (all positives
plus a matched number of negatives), so its global editing index, and hence its enrichment, is a
different quantity from the test fold's and the two enrichment curves must not be compared by
level. Their SHAPES are what matters: train enrichment climbing while test enrichment falls is
memorisation, which is the thing being looked for.

The test fold is preloaded into host RAM once per fold, so scoring it 30 times costs 30 GPU passes
rather than 30 re-reads of the memmap.

Usage:
  python epoch_curve.py --prjna PRJNA565401_ABEmax --head logmse --epochs 30 --train-cap 400000
"""
from __future__ import annotations
import argparse, json, os, sys, time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

PH = os.environ.get("PH")   # the original training module, see README.md
if not PH:
    raise SystemExit("set PH to the directory holding oof_universe_gated.py: this driver\n"
                     "imports the published trunk, loader and enrich() from it rather than\n"
                     "reimplementing them")
sys.path.insert(0, PH)
import oof_universe_gated as og
from oof_universe_gated import AttnNet, GatedNet, enrich, SEED

WORK = os.environ.get("WORK", os.path.expanduser("~/curve"))
og.HERE = WORK          # load() reads WORK/out/uni_<prjna>; WORK/out is a symlink to the store


# ----------------------------------------------------------------- losses (mirrors train_predict)
def loss_of(out, rt, head):
    if head == "logmse":
        return ((out - torch.log1p(100 * rt)) ** 2).mean()
    if head == "focal":
        y = (rt > 0.01).float()
        ce = torch.nn.functional.binary_cross_entropy_with_logits(out, y, reduction="none")
        p = torch.sigmoid(out)
        pt = torch.where(y > 0.5, p, 1 - p)
        return (0.25 * (1 - pt) ** 2 * ce).mean()
    raise SystemExit(f"head {head} not instrumented")


def score_gpu(m, RNt, HDt, CONt, bs):
    """score rows already resident on the GPU (the training fold)."""
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(RNt), bs):
            out.append(m(RNt[i:i + bs].float(), HDt[i:i + bs], CONt[i:i + bs]).float().cpu().numpy())
    return np.concatenate(out)


def score_ram(m, RNh, HDh, CONh, dev, bs):
    """score rows held in host RAM (the test fold), streaming to the GPU."""
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(RNh), bs):
            o = m(torch.from_numpy(RNh[i:i + bs]).to(dev).float(),
                  torch.from_numpy(HDh[i:i + bs]).to(dev).float(),
                  torch.from_numpy(CONh[i:i + bs]).to(dev))
            out.append(o.float().cpu().numpy())
    return np.concatenate(out)


def side_metrics(pred, rate_s, cov_s, ybin_s, head):
    """AUROC + published enrichment on an arbitrary row subset. logmse ranks by the raw score."""
    G, rows = enrich(pred, rate_s, cov_s)
    d = {"global_index": G, "enr_0.1pct": rows[0]["enr"], "idx_0.1pct": rows[0]["idx"],
         "enr_1pct": rows[2]["enr"]}
    d["auroc"] = round(float(roc_auc_score(ybin_s, pred)), 5) if 0 < ybin_s.mean() < 1 else None
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prjna", required=True)
    ap.add_argument("--head", default="logmse", choices=["logmse", "focal"])
    ap.add_argument("--arch", default="attn2L", choices=["attn2L", "gated"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--train-cap", type=int, default=400000)
    ap.add_argument("--bs", type=int, default=0)
    # The published trainer hardcodes AdamW lr 2e-3 / wd 1e-4. Exposed so hyper-parameter
    # sensitivity can be measured without touching the published default.
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--tag", default="", help="suffix for the output name, e.g. _lr4e-3_bs3072")
    ap.add_argument("--folds", type=int, default=5)
    # Residency of the TRAINING fold. The published trainer preloads it to the GPU purely for
    # speed. At the published 1,500,000 cap that fold is ~12.2 GB (RNA-FM 7.7 + contact 3.9 +
    # hand 0.6) and will not fit a 16 GB V100: it OOMs on the preload itself, so no batch size
    # rescues it. Streaming keeps the fold in host RAM and copies each batch across, which is
    # numerically identical (same rows, same order, same RNG stream, ~49 MB per batch) and only
    # costs transfer time. "auto" streams when the preload would not comfortably fit.
    ap.add_argument("--train-residency", default="auto", choices=["auto", "gpu", "host"])
    ap.add_argument("--out", default=None)
    # The per-epoch out-of-fold matrix is only needed for the prevalence-matched loss
    # curves. The HP sweep reads its numbers from the json, so it skips the write and
    # keeps roughly half a gigabyte per run off a nearly full root disk.
    ap.add_argument("--metrics-last-only", action="store_true",
                    help="score the folds only after the final epoch (HP sweeps); the per-epoch "
                         "train/test curves are then not produced, but the final pooled value is "
                         "computed exactly as usual")
    ap.add_argument("--no-oofep", action="store_true",
                    help="do not save the per-epoch out-of-fold prediction matrix")
    a = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(SEED); np.random.seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    EP = a.epochs

    meta, RN, HD, CON = og.load(a.prjna, 0)          # 0 -> full universe, memmap-backed
    cov = meta.cov_t.values.astype(float)
    rate = meta.rate_t.values.astype(float)
    ed = cov * rate
    ybin = (rate > 0.01).astype(np.int64)
    genes = meta.gene.astype(str).values
    N = len(meta)
    print(f"[curve {a.prjna}] {N:,} sites  pos_rate={ybin.mean():.4f}  dev={dev}  "
          f"epochs={EP}  cap={a.train_cap:,}", flush=True)

    bs = a.bs or (6144 if a.arch == "attn2L" else 12288)
    oof_ep = np.full((EP, N), np.nan, np.float32)    # pooled OOF at every epoch
    per_fold = []
    rng = np.random.default_rng(SEED)                # SAME draw order as the published fold loop
    _Xsplit = np.empty((N, 1), np.int8)
    splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(_Xsplit, ybin, genes))

    ckdir = (a.out or os.path.join(WORK,
             f"curve_{a.prjna}_{a.arch}_{a.head}{a.tag}.json")) + ".folds"
    os.makedirs(ckdir, exist_ok=True)

    for f, (tr, te) in enumerate(splits):
        # ---- train-cap balanced subsample, copied from oof_universe_gated.main (same rng draws)
        if len(tr) > a.train_cap:
            pos = tr[ybin[tr] == 1]; neg = tr[ybin[tr] == 0]
            neg = rng.choice(neg, size=min(max(a.train_cap - len(pos), len(pos)), len(neg)),
                             replace=False)
            tr = np.concatenate([pos, neg]); rng.shuffle(tr)
            if len(tr) > a.train_cap:
                tr = tr[:a.train_cap]
        if f >= a.folds:
            continue
        assert not (set(genes[tr]) & set(genes[te])), f"fold{f}: gene leak between train and test"

        # ---- resume: a completed fold is reloaded rather than retrained. The train-cap rng draws
        # above have already been consumed in order, so fold membership is identical either way.
        ck = os.path.join(ckdir, f"fold{f}.npz")
        if os.path.exists(ck):
            z = np.load(ck, allow_pickle=True)
            if z["te"].shape[0] == len(te) and (z["te"] == te).all():
                oof_ep[:, te] = z["pred"]
                per_fold.append(json.loads(str(z["rows"])))
                print(f"  fold{f}: RESUMED from {ck} ({time.time()-t0:.0f}s)", flush=True)
                continue
            print(f"  fold{f}: checkpoint stale (different test rows), retraining", flush=True)

        print(f"  fold{f}: train {len(tr):,} (pos {ybin[tr].mean():.3f})  test {len(te):,} "
              f"({time.time()-t0:.0f}s) loading test fold to RAM...", flush=True)
        RNh, HDh, CONh = RN[te], HD[te], CON[te]     # one gather, reused by every epoch
        print(f"    test fold in RAM: rnafm {RNh.nbytes/2**30:.1f}G contact {CONh.nbytes/2**30:.1f}G "
              f"({time.time()-t0:.0f}s)", flush=True)

        m = (AttnNet() if a.arch == "attn2L" else GatedNet()).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)

        RNtr_h, HDtr_h, CONtr_h = RN[tr], HD[tr], CON[tr]
        need = (RNtr_h.nbytes + CONtr_h.nbytes + HDtr_h.nbytes * (4 // max(HDtr_h.itemsize, 1))) / 2**30
        free_gb = (torch.cuda.mem_get_info(0)[0] / 2**30) if dev == "cuda" else 0.0
        stream = (a.train_residency == "host" or
                  (a.train_residency == "auto" and need + 4.0 > free_gb))
        print(f"    train fold {need:.1f} GB, GPU free {free_gb:.1f} GB -> "
              f"{'STREAM from host RAM' if stream else 'preload to GPU'}", flush=True)

        if stream:
            RNt = HDt = CONt = None
        else:
            RNt = torch.from_numpy(RNtr_h).to(dev)
            HDt = torch.from_numpy(HDtr_h).to(dev).float()
            CONt = torch.from_numpy(CONtr_h).to(dev)
            RNtr_h = HDtr_h = CONtr_h = None
        rt = torch.from_numpy(np.clip(rate[tr], 0, 1).astype(np.float32)).to(dev)
        n = len(tr)

        rate_tr, cov_tr, ybin_tr = rate[tr], cov[tr], ybin[tr]
        rate_te, cov_te, ybin_te = rate[te], cov[te], ybin[te]
        rows = []
        for ep in range(EP):
            m.train()
            perm = torch.randperm(n, device=dev)      # same RNG draw either way
            pnp = perm.cpu().numpy() if stream else None
            tot, nb = 0.0, 0
            for i in range(0, n, bs):
                opt.zero_grad()
                if stream:
                    j = np.sort(pnp[i:i + bs])        # sorted gather = sequential host reads
                    out = m(torch.from_numpy(RNtr_h[j]).to(dev).float(),
                            torch.from_numpy(HDtr_h[j]).to(dev).float(),
                            torch.from_numpy(CONtr_h[j]).to(dev))
                    idx = torch.from_numpy(j).to(dev)
                else:
                    idx = perm[i:i + bs]
                    out = m(RNt[idx].float(), HDt[idx], CONt[idx])
                loss = loss_of(out, rt[idx], a.head)
                loss.backward(); opt.step()
                tot += float(loss.detach()); nb += 1

            if a.metrics_last_only and ep < EP - 1:
                # sweep mode: the running train loss is free, everything else is deferred
                r = {"epoch": ep + 1, "train_loss_running": round(tot / max(nb, 1), 6),
                     "test_loss": None, "train": None, "test": None,
                     "secs": round(time.time() - t0, 1)}
                rows.append(r)
                print(f"    ep{ep+1:>3} trloss {r['train_loss_running']:.5f} "
                      f"(metrics deferred) ({r['secs']:.0f}s)", flush=True)
                continue
            ptr = (score_ram(m, RNtr_h, HDtr_h, CONtr_h, dev, bs) if stream
                   else score_gpu(m, RNt, HDt, CONt, bs))
            pte = score_ram(m, RNh, HDh, CONh, dev, bs)
            oof_ep[ep, te] = pte
            with torch.no_grad():
                lte = float(loss_of(torch.from_numpy(pte).to(dev),
                                    torch.from_numpy(np.clip(rate_te, 0, 1).astype(np.float32)).to(dev),
                                    a.head))
            r = {"epoch": ep + 1,
                 "train_loss_running": round(tot / max(nb, 1), 6),
                 "test_loss": round(lte, 6),
                 "train": side_metrics(ptr, rate_tr, cov_tr, ybin_tr, a.head),
                 "test": side_metrics(pte, rate_te, cov_te, ybin_te, a.head),
                 "secs": round(time.time() - t0, 1)}
            rows.append(r)
            print(f"    ep{ep+1:>3} trloss {r['train_loss_running']:.5f} teloss {r['test_loss']:.5f} "
                  f"| trAUC {r['train']['auroc']} teAUC {r['test']['auroc']} "
                  f"| trEnr {r['train']['enr_0.1pct']:.2f} teEnr {r['test']['enr_0.1pct']:.2f} "
                  f"({r['secs']:.0f}s)", flush=True)

        fold_rec = {"fold": f, "n_train": int(len(tr)), "n_test": int(len(te)), "epochs": rows}
        per_fold.append(fold_rec)
        np.savez_compressed(ck, te=te, pred=oof_ep[:, te], rows=json.dumps(fold_rec))
        print(f"  fold{f}: checkpointed to {ck}", flush=True)
        del RNt, HDt, CONt, RNtr_h, HDtr_h, CONtr_h, rt, RNh, HDh, CONh, m, opt
        torch.cuda.empty_cache()

    # ---------------------------------------------------- pooled OOF curve (comparable to Table S1)
    pooled = []
    for ep in range(EP):
        v = oof_ep[ep]
        ok = np.isfinite(v)
        if ok.sum() == 0:                            # metrics-last-only: this epoch was not scored
            pooled.append({"epoch": ep + 1, "n_scored": 0, "global_index": None, "auroc": None,
                           "enr_0.1pct": None, "idx_0.1pct": None, "enr_0.5pct": None,
                           "enr_1pct": None, "enr_5pct": None})
            continue
        if ok.sum() < N:                             # partial-fold run: score only what was covered
            vv, rr, cc, yy = v[ok], rate[ok], cov[ok], ybin[ok]
        else:
            vv, rr, cc, yy = v, rate, cov, ybin
        G, rws = enrich(vv, rr, cc)
        pooled.append({"epoch": ep + 1, "n_scored": int(ok.sum()), "global_index": G,
                       "auroc": round(float(roc_auc_score(yy, vv)), 5),
                       "enr_0.1pct": rws[0]["enr"], "idx_0.1pct": rws[0]["idx"],
                       "enr_0.5pct": rws[1]["enr"], "enr_1pct": rws[2]["enr"],
                       "enr_5pct": rws[3]["enr"]})
        print(f"  POOLED ep{ep+1:>3}  AUROC {pooled[-1]['auroc']:.5f}  "
              f"enr@0.1% {pooled[-1]['enr_0.1pct']:>8.3f}  enr@1% {pooled[-1]['enr_1pct']:>7.3f}",
              flush=True)

    res = {"prjna": a.prjna, "arch": f"{a.arch}-{a.head}", "epochs": EP,
           "train_cap": a.train_cap, "bs": bs, "lr": a.lr, "n_sites": int(N),
           "folds_run": a.folds, "pooled": pooled, "per_fold": per_fold,
           "wall_secs": round(time.time() - t0, 1)}
    out = a.out or os.path.join(WORK, f"curve_{a.prjna}_{a.arch}_{a.head}{a.tag}.json")
    json.dump(res, open(out, "w"), indent=1)
    if not a.no_oofep:
        np.save(out.replace(".json", "_oofep.npy"), oof_ep.astype(np.float32))

    # ---------------------------------------------------- the questions this was run to answer
    scored = [p for p in pooled if p.get("auroc") is not None]
    e20 = pooled[19] if EP >= 20 else None
    print(f"\n=== {a.prjna} ===")
    if len(scored) > 1:
        bl = max(scored, key=lambda p: p["auroc"])
        be = max(scored, key=lambda p: p["enr_0.1pct"])
        print(f"best pooled AUROC      epoch {bl['epoch']}  ({bl['auroc']:.5f})")
        print(f"best pooled enr@0.1%   epoch {be['epoch']}  ({be['enr_0.1pct']:.3f}x)")
    else:
        print(f"(metrics-last-only: {len(scored)} epoch scored, no best-epoch comparison)")
    if e20 and e20.get("auroc") is not None:
        print(f"epoch 20               AUROC {e20['auroc']:.5f}  enr@0.1% {e20['enr_0.1pct']:.3f}x"
              f"   <-- compare to the published JSON")
    print(f"WROTE {out}  ({res['wall_secs']:.0f}s)")


if __name__ == "__main__":
    main()
