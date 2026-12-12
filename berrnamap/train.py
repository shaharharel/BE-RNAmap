"""Training and out-of-fold evaluation for BE-RNAmap.

One protocol is shared by every arm and every editor, so that ablation rows and
cross-editor comparisons are like-for-like:

    folds       StratifiedGroupKFold(5, shuffle=True, random_state=0) grouped by
                gene, stratified on edited-site prevalence. Every position in a
                gene lands in the same fold, so a position is only ever scored by
                a model that never saw its gene.
    train cap   400,000 positions per fold. All edited positions are kept and
                unedited positions are subsampled to at least a one-to-one
                negative-to-positive balance.
    optimiser   AdamW, learning rate 2e-3, weight decay 1e-4, 20 fixed epochs,
                batch size 8192. No validation split and no early stopping.
    objective   TadA and APOBEC editors regress log(1 + 100 * rate) under MSE.
                ADAR editors classify the clipped treated-minus-control
                difference at delta > 0.01 under focal loss (gamma 2, alpha 0.25),
                because endogenous A-to-I editing makes the raw rate ambiguous.

Out-of-fold predictions from the five folds are concatenated into a single
ranking over the scored universe, which is what every reported metric is
computed from.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold

from .model import make_model

SEED = 0
EDIT_THRESHOLD = 0.01
TRAIN_CAP = 400_000
EPOCHS = 20
BATCH_SIZE = 8192
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-4

LOSSES = ("logmse", "focal")


def set_determinism(seed: int = SEED, device: str = "cpu"):
    """Seed every RNG and ask torch for deterministic kernels.

    On CUDA, adaptive_avg_pool2d_backward has no deterministic implementation,
    so determinism is requested in warn-only mode there. Seeding and
    cudnn.deterministic still apply, so repeated GPU runs agree to within
    floating-point reduction order.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        torch.use_deterministic_algorithms(True, warn_only=(device != "cpu"))
    except Exception:
        pass
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if device == "cpu":
        torch.set_num_threads(1)
    return torch.device(device)


def focal_bce(logits, target, gamma: float = 2.0, alpha: float = 0.25):
    """Focal binary cross-entropy, the published ADAR objective."""
    prob = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p_t = torch.where(target > 0.5, prob, 1 - prob)
    alpha_t = torch.where(target > 0.5,
                          torch.full_like(target, alpha),
                          torch.full_like(target, 1 - alpha))
    return (alpha_t * (1 - p_t) ** gamma * ce).mean()


def make_folds(edited, genes, seed: int = SEED):
    """The canonical held-out-gene split, shared by training and inference."""
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    dummy = np.empty((len(edited), 1), np.int8)
    return list(splitter.split(dummy, edited, genes))


def cap_training_fold(train_idx, edited, rng, cap: int = TRAIN_CAP):
    """Cap one training fold, keeping every edited position.

    Unedited positions are subsampled to fill the remaining budget, but never
    below the number of edited positions, so the fold keeps at least a
    one-to-one balance even when edited positions are abundant.
    """
    if len(train_idx) <= cap:
        return train_idx
    pos = train_idx[edited[train_idx] == 1]
    neg = train_idx[edited[train_idx] == 0]
    n_neg = min(max(cap - len(pos), len(pos)), len(neg))
    neg = rng.choice(neg, size=n_neg, replace=False)
    capped = np.concatenate([pos, neg])
    rng.shuffle(capped)
    return capped[:cap] if len(capped) > cap else capped


def make_target(loss: str, rate, edited, index, device):
    """Build the per-batch target for the chosen objective."""
    if loss == "focal":
        return torch.from_numpy(edited[index].astype(np.float32)).to(device)
    clipped = np.clip(rate[index], 0, 1).astype(np.float32)
    return torch.log1p(100 * torch.from_numpy(clipped)).to(device)


def _train_fold(model, get_inputs, train_idx, rate, edited, device, loss,
                epochs, batch_size, gamma, alpha):
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                            weight_decay=WEIGHT_DECAY)
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(train_idx), generator=generator).numpy()
        for start in range(0, len(train_idx), batch_size):
            batch = train_idx[order[start:start + batch_size]]
            opt.zero_grad()
            out = model(*get_inputs(batch, device))
            target = make_target(loss, rate, edited, batch, device)
            step_loss = (focal_bce(out, target, gamma, alpha) if loss == "focal"
                         else ((out - target) ** 2).mean())
            step_loss.backward()
            opt.step()
    return model


@torch.no_grad()
def predict(model, get_inputs, index, device, batch_size: int = 16384):
    model.eval()
    chunks = []
    for start in range(0, len(index), batch_size):
        batch = index[start:start + batch_size]
        chunks.append(model(*get_inputs(batch, device)).cpu().numpy())
    return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)


def fit_oof(arm, get_inputs, rate, genes, *, loss="logmse", edited=None,
            ckpt_dir=None, seed=SEED, epochs=EPOCHS, batch_size=BATCH_SIZE,
            train_cap=TRAIN_CAP, gamma=2.0, alpha=0.25, device="cpu",
            progress=None):
    """Train five held-out-gene folds and return the concatenated OOF predictions.

    ``get_inputs(index, device)`` returns the model's forward arguments for the
    given row indices. When ``ckpt_dir`` is set, each fold's parameters and a
    config describing the run are written there.
    """
    if loss not in LOSSES:
        raise ValueError(f"unknown loss {loss!r}; expected one of {', '.join(LOSSES)}")
    n = len(rate)
    if edited is None:
        edited = (rate > EDIT_THRESHOLD).astype(np.int64)
    if len(genes) != n or len(edited) != n:
        raise ValueError("rate, genes and edited must have the same length")

    dev = set_determinism(seed, device)
    rng = np.random.default_rng(seed)
    oof = np.full(n, np.nan, np.float32)

    for fold, (train_idx, test_idx) in enumerate(make_folds(edited, genes, seed)):
        train_idx = cap_training_fold(train_idx, edited, rng, train_cap)
        # Reset the RNG per fold so each fold's parameters are independent of
        # the order folds happen to run in.
        set_determinism(seed, device)
        model = make_model(arm, dev)
        _train_fold(model, get_inputs, train_idx, rate, edited, dev, loss,
                    epochs, batch_size, gamma, alpha)
        oof[test_idx] = predict(model, get_inputs, test_idx, dev)
        if ckpt_dir:
            os.makedirs(ckpt_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(ckpt_dir, f"fold{fold}.pt"))
        if progress:
            progress(fold, len(train_idx), len(test_idx))

    if ckpt_dir:
        json.dump({"arm": arm, "loss": loss, "seed": seed, "folds": 5,
                   "epochs": epochs, "batch_size": batch_size,
                   "train_cap": train_cap, "n": int(n),
                   "target": "edited>0.01" if loss == "focal" else "log1p(100*rate)"},
                  open(os.path.join(ckpt_dir, "config.json"), "w"), indent=2)
    return oof


def infer_oof(arm, get_inputs, rate, genes, ckpt_dir, *, edited=None, device="cpu"):
    """Reproduce the OOF predictions from saved fold parameters, without training.

    The fold split is recomputed from the same inputs and seed, so each position
    is scored by exactly the fold model that held its gene out.
    """
    config = json.load(open(os.path.join(ckpt_dir, "config.json")))
    seed = config.get("seed", SEED)
    dev = set_determinism(seed, device)
    if edited is None:
        edited = (rate > EDIT_THRESHOLD).astype(np.int64)
    oof = np.full(len(rate), np.nan, np.float32)
    for fold, (_, test_idx) in enumerate(make_folds(edited, genes, seed)):
        model = make_model(arm, dev)
        state = torch.load(os.path.join(ckpt_dir, f"fold{fold}.pt"), map_location=dev)
        model.load_state_dict(state)
        oof[test_idx] = predict(model, get_inputs, test_idx, dev)
    if np.isnan(oof).any():
        raise RuntimeError("NaN in reproduced OOF: fold split does not match the checkpoints")
    return oof
