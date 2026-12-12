"""BE-RNAmap model definitions.

Five input configurations share one training protocol. Four are single-modality
baselines used for the modality ablation; the fifth, ``berrnamap``, is the full
model reported in the paper.

    motif     MLP over the 84-column central +/-10 one-hot encoding
    rnafm     MLP over the RNA-FM centre token (640d)
    struct    ContactCNN over the 51x51 ViennaRNA contact map, plus loop geometry
    berrnamap Two-layer attention over six modality tokens and a CLS token

The attention model embeds four pooled RNA-FM vectors, one contact-map summary
and one hand-feature vector as six tokens of width 128, prepends a learned CLS
token, applies two pre-norm transformer blocks, and reads the prediction off the
CLS position.
"""
from __future__ import annotations

import torch
import torch.nn as nn

ARMS = ("motif", "rnafm", "struct", "berrnamap")

# Input widths for the plain-MLP arms.
_MLP_WIDTH = {"motif": 84, "rnafm": 640}


class ContactCNN(nn.Module):
    """Summarise a 51x51 binary contact map as a fixed-width vector."""

    def __init__(self, out_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.GELU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.GELU(), nn.AdaptiveAvgPool2d(3),
            nn.Flatten(),
            nn.Linear(32 * 9, out_dim), nn.GELU(),
        )

    def forward(self, contact):
        return self.net(contact.unsqueeze(1))


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.GELU(), nn.LayerNorm(256),
            nn.Linear(256, hidden), nn.GELU(), nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class StructNet(nn.Module):
    """Structure-only arm: contact map plus nine loop-geometry descriptors."""

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.cnn = ContactCNN(64)
        self.head = nn.Sequential(
            nn.Linear(64 + 9, hidden), nn.GELU(), nn.LayerNorm(hidden),
            nn.Linear(hidden, 1),
        )

    def forward(self, contact, loop9):
        return self.head(torch.cat([self.cnn(contact), loop9], -1)).squeeze(-1)


class TokenEmbed(nn.Module):
    """Project the three input blocks into six tokens of equal width.

    The RNA-FM block is 2560d, stored as four concatenated 640d poolings of the
    201-nt window; each becomes its own token so attention can weigh them
    separately. The contact map and the 93 hand features supply one token each.
    """

    def __init__(self, dim: int = 128):
        super().__init__()
        self.rnafm = nn.Linear(640, dim)
        self.cnn = ContactCNN(64)
        self.contact = nn.Linear(64, dim)
        self.hand = nn.Linear(93, dim)

    def forward(self, rnafm, hand, contact):
        tokens = [self.rnafm(rnafm[:, i * 640:(i + 1) * 640]) for i in range(4)]
        tokens.append(self.contact(self.cnn(contact)))
        tokens.append(self.hand(hand))
        return torch.stack(tokens, 1)


class Block(nn.Module):
    """Pre-norm transformer block."""

    def __init__(self, dim: int = 128, heads: int = 4, ff_dim: int = 256):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True, dropout=0.1)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ff_dim), nn.GELU(), nn.Linear(ff_dim, dim))

    def forward(self, x):
        normed = self.norm1(x)
        attended, _ = self.attn(normed, normed, normed)
        x = x + attended
        return x + self.ff(self.norm2(x))


class BERNAmap(nn.Module):
    """The full model: attention over six modality tokens, read out at CLS."""

    def __init__(self, dim: int = 128, layers: int = 2, heads: int = 4):
        super().__init__()
        self.embed = TokenEmbed(dim)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(layers)])
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 1)

    def forward(self, rnafm, hand, contact):
        tokens = self.embed(rnafm, hand, contact)
        cls = self.cls.expand(tokens.shape[0], -1, -1)
        x = torch.cat([cls, tokens], 1)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x[:, 0])).squeeze(-1)


def make_model(arm: str, device) -> nn.Module:
    """Build the model for one arm name."""
    if arm in _MLP_WIDTH:
        return MLP(_MLP_WIDTH[arm]).to(device)
    if arm == "struct":
        return StructNet().to(device)
    if arm == "berrnamap":
        return BERNAmap().to(device)
    raise ValueError(f"unknown arm {arm!r}; expected one of {', '.join(ARMS)}")
