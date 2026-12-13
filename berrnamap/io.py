"""Reading the sharded feature store produced by pipeline/06_featurize.py.

A universe is a directory of shards, each holding the metadata, hand features,
packed contact maps and optionally RNA-FM embeddings for a slice of positions.
Shards are read in sorted order and concatenated, so row i of the loaded arrays
is row i of the concatenated metadata and predictions can be written back
without a join.

Contact maps are stored bit-packed and unpacked per batch rather than up front.
A five-million-position universe is 1.8 GB packed against 29 GB unpacked, which
is the difference between training on the full universe and subsampling it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .features import CONTACT_SIZE, HAND_DIM, MOTIF_DIM, unpack_contacts

RNAFM_DIM = 2560


class Universe:
    """One construct's featurized positions, loaded from a shard directory."""

    def __init__(self, path, require_rnafm: bool = False):
        self.path = Path(path)
        metas = sorted(self.path.glob("meta_*.parquet"))
        if not metas:
            raise FileNotFoundError(
                f"no meta_*.parquet in {self.path}. Run pipeline/06_featurize.py first.")

        self.meta = pd.concat([pd.read_parquet(p) for p in metas], ignore_index=True)
        self.hand = self._stack("hand", metas)
        self.contact_packed = self._stack("contact", metas)
        self.rnafm = None
        if (self.path / metas[0].name.replace("meta", "rnafm").replace(".parquet", ".npy")).exists():
            self.rnafm = self._stack("rnafm", metas)
        elif require_rnafm:
            raise FileNotFoundError(
                f"no rnafm_*.npy in {self.path}. The full model needs RNA-FM "
                f"embeddings; re-run pipeline/06_featurize.py with --rnafm, or "
                f"train a single-modality arm instead.")

        n = len(self.meta)
        for name, array, width in [("hand", self.hand, HAND_DIM),
                                   ("rnafm", self.rnafm, RNAFM_DIM)]:
            if array is None:
                continue
            if len(array) != n:
                raise ValueError(f"{name} has {len(array)} rows, metadata has {n}")
            if array.shape[1] != width:
                raise ValueError(f"{name} is {array.shape[1]} wide, expected {width}")
        if len(self.contact_packed) != n:
            raise ValueError(f"contact has {len(self.contact_packed)} rows, metadata has {n}")

    def _stack(self, prefix, metas):
        parts = []
        for meta_path in metas:
            name = meta_path.name.replace("meta", prefix).replace(".parquet", ".npy")
            path = self.path / name
            if not path.exists():
                if prefix == "rnafm":
                    return None
                raise FileNotFoundError(f"missing {path} for {meta_path.name}")
            parts.append(np.load(path))
        return np.concatenate(parts)

    def __len__(self):
        return len(self.meta)

    @property
    def genes(self):
        return self.meta.gene.to_numpy()

    @property
    def target(self):
        return self.meta.target.to_numpy(np.float32)

    @property
    def motif(self):
        """The 84-column one-hot of the central +/-10 bases.

        The same block the motif arm consumes, exposed on its own because the
        k-mer and PWM baselines read sequence directly and need no genome.
        """
        return self.hand[:, :MOTIF_DIM]

    def contacts(self, index):
        """Unpack contact maps for the given rows."""
        return unpack_contacts(self.contact_packed[index]).astype(np.float32)

    def inputs_for(self, arm):
        """Build the ``get_inputs`` callable the trainer expects for one arm."""
        if arm == "motif":
            block = self.hand[:, :84]
            return lambda idx, dev: (torch.from_numpy(block[idx]).to(dev),)
        if arm == "rnafm":
            if self.rnafm is None:
                raise ValueError("the rnafm arm needs RNA-FM embeddings")
            block = self.rnafm[:, -640:]
            return lambda idx, dev: (torch.from_numpy(block[idx]).to(dev),)
        if arm == "struct":
            loop = self.hand[:, 84:93]
            return lambda idx, dev: (torch.from_numpy(self.contacts(idx)).to(dev),
                                     torch.from_numpy(loop[idx]).to(dev))
        if arm == "berrnamap":
            if self.rnafm is None:
                raise ValueError("the full model needs RNA-FM embeddings")
            return lambda idx, dev: (torch.from_numpy(self.rnafm[idx]).to(dev),
                                     torch.from_numpy(self.hand[idx]).to(dev),
                                     torch.from_numpy(self.contacts(idx)).to(dev))
        raise ValueError(f"unknown arm {arm!r}")
