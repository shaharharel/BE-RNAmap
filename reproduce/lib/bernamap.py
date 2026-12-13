"""bernamap.py -- self-contained model + seeded train/infer for the reproduce/ harness.

This makes reproduce/ independent of experiments/phase4_arch/: the model classes are copied
VERBATIM from experiments/phase4_arch/ablate_mlp.py (the canonical training script) so that
published-checkpoint inference here is bit-compatible with how the checkpoints were trained.

What this module adds over ablate_mlp.py:
  * `set_determinism()`  -- full determinism (CPU default): torch.use_deterministic_algorithms(True),
                            manual_seed(0), cudnn.deterministic, single-thread, so a forward pass from
                            saved params is reproducible run-to-run.
  * `fit_and_save()`     -- seed-0 5-fold held-out-gene OOF training that SAVES per-fold checkpoints
                            (fold{f}.pt) + config.json (the PARAMS bundle).
  * `infer_from_ckpt()`  -- load the saved params and regenerate the OOF predictions deterministically,
                            NO training. This is the Tier-1 reproduction primitive.

Arms:
  motif          MLP(84)      hand motif cols 0:84                     (k-mer floor)
  rnafm          MLP(640)     RNA-FM center token (last 640 of 2560)
  struct         StructNet    ContactCNN(51x51) + loop9 (hand 84:93)
  deaminaformer  AttnNet      2-layer attention over 6 modality tokens (all modalities)
  adar_ms        MLP(94)      motif84 + struct10  (the ADAR endogenous-site head; CPU proof arm)
"""
from __future__ import annotations
import json, os
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold

SEED = 0
EDIT_THR = 0.01


# --------------------------------------------------------------------------- determinism
def set_determinism(seed: int = SEED, device: str = "cpu"):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        # Strict determinism on CPU (the ADAR train->save->infer proof loop asserts bit-exactness).
        # On CUDA, adaptive_avg_pool2d_backward has no deterministic kernel, so fall back to
        # warn_only there -- matching how ablate_mlp.py (which never set this flag) trained the
        # published GPU checkpoints. Seeding + cudnn.deterministic still apply.
        torch.use_deterministic_algorithms(True, warn_only=(device != "cpu"))
    except Exception:
        pass
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if device == "cpu":
        torch.set_num_threads(1)      # single-thread CPU reductions are order-stable
    return torch.device(device)


# --------------------------------------------------------------------------- models
# (verbatim from experiments/phase4_arch/ablate_mlp.py -- keep in sync if that ever changes)
class ContactCNN(nn.Module):
    def __init__(s, o=64):
        super().__init__(); s.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.GELU(), nn.AdaptiveAvgPool2d(3), nn.Flatten(),
            nn.Linear(32 * 9, o), nn.GELU())
    def forward(s, c): return s.net(c.unsqueeze(1))


class MLP(nn.Module):
    def __init__(s, din, z=128):
        super().__init__(); s.net = nn.Sequential(
            nn.Linear(din, 256), nn.GELU(), nn.LayerNorm(256),
            nn.Linear(256, z), nn.GELU(), nn.Linear(z, 1))
    def forward(s, x): return s.net(x).squeeze(-1)


class StructNet(nn.Module):
    def __init__(s, z=128):
        super().__init__(); s.cnn = ContactCNN(64)
        s.head = nn.Sequential(nn.Linear(64 + 9, z), nn.GELU(), nn.LayerNorm(z), nn.Linear(z, 1))
    def forward(s, con, loop9): return s.head(torch.cat([s.cnn(con), loop9], -1)).squeeze(-1)


class TokenEmbed(nn.Module):
    def __init__(s, d=128):
        super().__init__(); s.tr = nn.Linear(640, d); s.cnn = ContactCNN(64); s.tc = nn.Linear(64, d); s.tm = nn.Linear(93, d)
    def forward(s, rn, hd, con):
        toks = [s.tr(rn[:, i * 640:(i + 1) * 640]) for i in range(4)]
        toks.append(s.tc(s.cnn(con))); toks.append(s.tm(hd))
        return torch.stack(toks, 1)


class Block(nn.Module):
    def __init__(s, d=128, heads=4, ff=256):
        super().__init__(); s.attn = nn.MultiheadAttention(d, heads, batch_first=True, dropout=0.1)
        s.ln1 = nn.LayerNorm(d); s.ln2 = nn.LayerNorm(d)
        s.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
    def forward(s, x):
        a, _ = s.attn(s.ln1(x), s.ln1(x), s.ln1(x)); x = x + a
        return x + s.ff(s.ln2(x))


class AttnNet(nn.Module):          # DeaminaFormer
    def __init__(s, d=128, layers=2, heads=4):
        super().__init__(); s.emb = TokenEmbed(d); s.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        s.cls = nn.Parameter(torch.zeros(1, 1, d)); s.ln = nn.LayerNorm(d); s.head = nn.Linear(d, 1)
    def forward(s, rn, hd, con):
        t = s.emb(rn, hd, con); x = torch.cat([s.cls.expand(t.shape[0], -1, -1), t], 1)
        for b in s.blocks: x = b(x)
        return s.head(s.ln(x[:, 0])).squeeze(-1)


ARMS = ("motif", "rnafm", "struct", "deaminaformer", "adar_ms")
_ARM_DIN = {"motif": 84, "rnafm": 640, "adar_ms": 94}


def make_model(arm, dev):
    if arm in _ARM_DIN and arm != "struct":
        if arm == "motif":   return MLP(84).to(dev)
        if arm == "rnafm":   return MLP(640).to(dev)
        if arm == "adar_ms": return MLP(94).to(dev)
    if arm == "struct":        return StructNet().to(dev)
    if arm == "deaminaformer": return AttnNet().to(dev)
    raise ValueError(arm)


# --------------------------------------------------------------------------- train / infer
def _folds(n, ybin, gene, seed=SEED):
    """The one canonical held-out-gene split shared by train and infer (so OOF is reproducible)."""
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(n), ybin, gene))


def _train_one(model, get_inputs, tr, rate, dev, epochs, bs, lr=2e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(tr)
    g = torch.Generator(device="cpu").manual_seed(SEED)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g).numpy()
        for i in range(0, n, bs):
            b = tr[perm[i:i + bs]]
            opt.zero_grad()
            out = model(*get_inputs(b, dev))
            tgt = torch.log1p(100 * torch.from_numpy(np.clip(rate[b], 0, 1).astype(np.float32)).to(dev))
            loss = ((out - tgt) ** 2).mean()
            loss.backward(); opt.step()
    return model


@torch.no_grad()
def _predict(model, get_inputs, idx, dev, bs=16384):
    model.eval(); out = []
    for i in range(0, len(idx), bs):
        out.append(model(*get_inputs(idx[i:i + bs], dev)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def fit_and_save(arm, get_inputs, n, rate, gene, ckpt_dir, ybin=None,
                 seed=SEED, epochs=15, bs=4096, device="cpu"):
    """Seed-0 5-fold held-out-gene OOF training that SAVES per-fold params. Returns the OOF preds."""
    dev = set_determinism(seed, device)
    os.makedirs(ckpt_dir, exist_ok=True)
    if ybin is None:
        ybin = (rate > EDIT_THR).astype(np.int64)
    oof = np.full(n, np.nan, np.float32)
    for f, (tr, te) in enumerate(_folds(n, ybin, gene, seed)):
        set_determinism(seed, device)                      # reset RNG per fold -> fold params independent of order
        model = make_model(arm, dev)
        _train_one(model, get_inputs, tr, rate, dev, epochs, bs)
        torch.save(model.state_dict(), os.path.join(ckpt_dir, f"fold{f}.pt"))
        oof[te] = _predict(model, get_inputs, te, dev)
    json.dump({"arm": arm, "seed": seed, "folds": 5, "epochs": epochs, "bs": bs,
               "target": "log1p(100*rate)", "n": int(n)},
              open(os.path.join(ckpt_dir, "config.json"), "w"), indent=2)
    return oof


def infer_from_ckpt(arm, get_inputs, n, rate, gene, ckpt_dir, ybin=None, device="cpu"):
    """Load saved per-fold params and regenerate the OOF predictions. NO training.

    The held-out-gene split is recomputed deterministically from (ybin, gene) with the saved seed,
    so each site is scored by exactly the fold model that held it out -- reproducing the OOF."""
    cfg = json.load(open(os.path.join(ckpt_dir, "config.json")))
    dev = set_determinism(cfg.get("seed", SEED), device)
    if ybin is None:
        ybin = (rate > EDIT_THR).astype(np.int64)
    oof = np.full(n, np.nan, np.float32)
    for f, (tr, te) in enumerate(_folds(n, ybin, gene, cfg.get("seed", SEED))):
        model = make_model(arm, dev)
        model.load_state_dict(torch.load(os.path.join(ckpt_dir, f"fold{f}.pt"), map_location=dev))
        oof[te] = _predict(model, get_inputs, te, dev)
    assert not np.isnan(oof).any(), "NaN in reproduced OOF (fold split mismatch?)"
    return oof
