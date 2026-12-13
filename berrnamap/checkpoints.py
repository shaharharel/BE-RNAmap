"""Loading trained parameters, including those written by the research code.

The modules in :mod:`berrnamap.model` were given readable names for this release.
The architecture did not change: a checkpoint from the research code holds the
same 41 tensors with the same shapes, under the older short names. Renaming the
modules without providing a translation would have stranded every set of
parameters that produced the published results, so the mapping lives here and
:func:`load_checkpoint` applies it.

The mapping is purely nominal. No tensor is reshaped, reordered or rescaled, and
a checkpoint that does not translate cleanly raises rather than loading
partially, which would leave some layers randomly initialised and silently
produce wrong predictions.
"""
from __future__ import annotations

from pathlib import Path

import torch

from .model import make_model

# Old name on the left, current name on the right. Applied longest-first so that
# `emb.tr.` is rewritten before the shorter `emb.` prefix can match it.
LEGACY_RENAMES = {
    "emb.tr.": "embed.rnafm.",      # the RNA-FM projection
    "emb.tc.": "embed.contact.",    # the contact-map projection
    "emb.tm.": "embed.hand.",       # the motif and loop projection
    "emb.cnn.": "embed.cnn.",       # the contact CNN
    ".ln1.": ".norm1.",             # pre-attention layer norm
    ".ln2.": ".norm2.",             # pre-feedforward layer norm
    "ln.": "norm.",                 # the final layer norm, at the top level
}


def translate_key(key: str) -> str:
    """Rewrite one parameter name from the research code's naming to this one."""
    for old, new in sorted(LEGACY_RENAMES.items(), key=lambda kv: -len(kv[0])):
        if key.startswith(old):
            return new + key[len(old):]
        if old.startswith(".") and old in key:
            return key.replace(old, new)
    return key


def is_legacy(state_dict) -> bool:
    """True if the parameter names came from the research code."""
    return any(k.startswith("emb.") or ".ln1." in k for k in state_dict)


def translate_state_dict(state_dict) -> dict:
    """Rewrite every parameter name, refusing to collapse two names into one."""
    out: dict = {}
    for key, value in state_dict.items():
        new_key = translate_key(key)
        if new_key in out:
            raise ValueError(
                f"translating {key!r} to {new_key!r} would overwrite a tensor "
                "already translated under that name; the mapping is wrong"
            )
        out[new_key] = value
    return out


def load_checkpoint(path, arm: str = "berrnamap", device: str = "cpu"):
    """Build the model for ``arm`` and load the parameters at ``path`` into it.

    Accepts both this repository's checkpoints and the research code's, and
    loads strictly either way: every parameter the model needs must be present.
    """
    obj = torch.load(Path(path), map_location=device, weights_only=False)

    # Some writers wrap the tensors in a dict alongside optimiser state or epoch
    # counters. Unwrap the common spellings before deciding anything else.
    state = obj
    if isinstance(obj, dict):
        for field in ("model", "state_dict", "sd", "weights"):
            if field in obj and isinstance(obj[field], dict):
                state = obj[field]
                break

    if not isinstance(state, dict) or not state:
        raise ValueError(f"{path}: no parameter tensors found")
    if not all(torch.is_tensor(v) for v in state.values()):
        raise ValueError(f"{path}: expected a mapping of names to tensors")

    if is_legacy(state):
        state = translate_state_dict(state)

    model = make_model(arm, device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model
