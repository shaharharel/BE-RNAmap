"""RNA-FM embeddings for candidate positions.

RNA-FM is a pretrained RNA language model. For each 201-nt window it produces a
640-dimensional vector per token; the full tensor for a multi-million-position
universe would be terabytes, so the window is pooled immediately after the
forward pass and only the pooled vector is kept.

Pooling takes four summaries over the central +/-25 tokens and concatenates
them, giving 2560 dimensions:

    mean    the average context, which is what a single-vector summary gives
    max     the strongest activation, which the mean washes out
    std     how much the context varies across the window
    centre  the token of the edited base itself

The model reads these as four separate tokens, so it can weigh them
independently rather than being handed one blended vector.

This step wants a GPU. On CPU it runs, slowly; the forward pass is the most
expensive part of the whole pipeline.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from berrnamap.features import CENTER, CONTACT_RADIUS, sense_window  # noqa: E402

POOLED_DIM = 2560
_MODEL = None


def load_model():
    """Load RNA-FM once per process and keep it."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    try:
        import fm
    except ImportError as exc:
        raise ImportError(
            "RNA-FM is not installed. Install it with `pip install rna-fm`, or "
            "omit --rnafm and train a single-modality arm instead."
        ) from exc
    import torch

    model, alphabet = fm.pretrained.rna_fm_t12()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.eval().to(device)
    if device == "cuda":
        model = model.half()
    _MODEL = (model, alphabet.get_batch_converter(), device)
    return _MODEL


def embed_sequences(sequences, batch_size: int = 128, progress=None):
    """Pool RNA-FM representations for a list of 201-nt RNA windows."""
    import torch

    model, batch_converter, device = load_model()
    out = np.zeros((len(sequences), POOLED_DIM), np.float32)
    lo, hi = CENTER - CONTACT_RADIUS, CENTER + CONTACT_RADIUS + 1

    for start in range(0, len(sequences), batch_size):
        chunk = list(sequences[start:start + batch_size])
        _, _, tokens = batch_converter([(str(i), s) for i, s in enumerate(chunk)])
        with torch.no_grad():
            rep = model(tokens.to(device), repr_layers=[12])["representations"][12]
        # Drop the beginning-of-sequence token, then take the central window.
        window = rep[:, 1:, :][:, lo:hi, :].float()
        pooled = torch.cat([window.mean(1), window.amax(1), window.std(1),
                            window[:, CONTACT_RADIUS, :]], dim=-1)
        out[start:start + len(chunk)] = pooled.cpu().numpy()
        if progress:
            progress(min(start + batch_size, len(sequences)), len(sequences))
    return out


def embed_shard(meta, fasta_path, batch_size: int = 128):
    """Embed every position in one featurization shard.

    Windows are rebuilt from the genome rather than carried through, so this
    stays independent of how the caller stored its sequences. A position whose
    window cannot be built gets a zero vector, matching how the hand and
    structure blocks drop it.
    """
    import pysam

    fasta = pysam.FastaFile(fasta_path)
    sequences, keep = [], []
    for i, row in enumerate(meta.itertuples()):
        seq = sense_window(fasta, row.chrom, int(row.pos), row.strand)
        if seq is not None:
            sequences.append(seq)
            keep.append(i)

    out = np.zeros((len(meta), POOLED_DIM), np.float32)
    if sequences:
        out[keep] = embed_sequences(
            sequences, batch_size,
            progress=lambda done, total: print(f"  [rna-fm] {done:,}/{total:,}", flush=True),
        )
    return out
