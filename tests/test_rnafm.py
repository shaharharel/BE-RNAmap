"""Tests for the RNA-FM pooling step.

The pretrained weights are a 100 MB download, so these tests exercise our
pooling and shard handling against a stand-in model rather than the real one.
What matters here is that the window is cut correctly, the four poolings are
concatenated in the expected order, and unusable positions get a zero row.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))

import rnafm_embed  # noqa: E402
from berrnamap.features import CENTER, CONTACT_RADIUS, WINDOW  # noqa: E402


class FakeModel:
    """Returns a representation whose values encode their token index."""

    def __init__(self, dim=640):
        self.dim = dim

    def __call__(self, tokens, repr_layers):
        batch, length = tokens.shape
        rep = torch.arange(length, dtype=torch.float32).reshape(1, length, 1)
        rep = rep.expand(batch, length, self.dim).contiguous()
        return {"representations": {12: rep}}


def fake_batch_converter(pairs):
    """Mimics the alphabet converter: one BOS token, then one per base."""
    lengths = {len(s) for _, s in pairs}
    assert len(lengths) == 1
    n = lengths.pop()
    return None, None, torch.zeros(len(pairs), n + 1, dtype=torch.long)


@pytest.fixture
def stub_model(monkeypatch):
    monkeypatch.setattr(rnafm_embed, "_MODEL",
                        (FakeModel(), fake_batch_converter, "cpu"))
    yield
    monkeypatch.setattr(rnafm_embed, "_MODEL", None)


def test_pooled_width_matches_the_model_input():
    assert rnafm_embed.POOLED_DIM == 2560


def test_embedding_has_one_pooled_row_per_sequence(stub_model):
    seqs = ["A" * WINDOW, "C" * WINDOW, "G" * WINDOW]
    out = rnafm_embed.embed_sequences(seqs, batch_size=2)
    assert out.shape == (3, 2560)


def test_the_four_poolings_are_concatenated_in_order(stub_model):
    """The stub numbers each token by its index, so every block is predictable.

    Tokenisation prepends one BOS token, so the value carried by sequence base
    j is j + 1. The window therefore spans values CENTER-24 .. CENTER+26 and
    its centre slot carries CENTER+1, which is the edited base.
    """
    out = rnafm_embed.embed_sequences(["A" * WINDOW], batch_size=1)[0]
    values = np.arange(CENTER - CONTACT_RADIUS, CENTER + CONTACT_RADIUS + 1) + 1
    assert out[:640] == pytest.approx(values.mean())                 # mean
    assert out[640:1280] == pytest.approx(float(values.max()))       # max
    assert out[1280:1920] == pytest.approx(values.std(ddof=1), rel=1e-4)  # std
    assert out[1920:] == pytest.approx(float(CENTER + 1))            # centre token


def test_window_is_the_central_51_tokens_not_the_whole_sequence(stub_model):
    """The pooled max must come from inside the window, not the sequence end."""
    out = rnafm_embed.embed_sequences(["A" * WINDOW], batch_size=1)[0]
    assert out[640] == pytest.approx(float(CENTER + CONTACT_RADIUS + 1))
    assert out[640] < WINDOW - 1


def test_centre_slot_holds_the_edited_base(stub_model):
    """The fourth block must be the edited base's own token, not a neighbour."""
    out = rnafm_embed.embed_sequences(["A" * WINDOW], batch_size=1)[0]
    mean_of_window = out[0]
    assert out[1920] == pytest.approx(float(CENTER + 1))
    assert out[1920] == pytest.approx(mean_of_window, abs=1.0)


def test_batching_does_not_change_the_result(stub_model):
    seqs = ["A" * WINDOW] * 5
    one = rnafm_embed.embed_sequences(seqs, batch_size=1)
    many = rnafm_embed.embed_sequences(seqs, batch_size=5)
    assert np.allclose(one, many)


class FakeFasta:
    def __init__(self, seq):
        self.seq = seq

    def fetch(self, chrom, start, end):
        if start < 0 or end > len(self.seq):
            return None
        return self.seq[start:end]


def test_shard_embedding_zeroes_positions_without_a_window(stub_model, monkeypatch):
    """A position whose window runs off the contig gets zeros, not a crash."""
    monkeypatch.setitem(sys.modules, "pysam",
                        type("m", (), {"FastaFile": lambda _p: FakeFasta("A" * 1000)}))
    meta = pd.DataFrame({"chrom": ["chr1", "chr1"],
                         "pos": [500, 5],      # the second is too close to the start
                         "strand": ["+", "+"]})
    out = rnafm_embed.embed_shard(meta, "ignored")
    assert out.shape == (2, 2560)
    assert np.abs(out[0]).sum() > 0
    assert np.abs(out[1]).sum() == 0


def test_featurize_stage_can_import_the_module_as_a_script():
    """06_featurize.py imports rnafm_embed by bare name; that must resolve."""
    result = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0, 'pipeline'); "
         "import rnafm_embed; print(rnafm_embed.POOLED_DIM)"],
        capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr
    assert "2560" in result.stdout


def test_missing_rna_fm_package_gives_an_actionable_message(monkeypatch):
    monkeypatch.setattr(rnafm_embed, "_MODEL", None)
    monkeypatch.setitem(sys.modules, "fm", None)
    real_import = __builtins__["__import__"] if isinstance(__builtins__, dict) else __builtins__.__import__

    def blocked(name, *args, **kwargs):
        if name == "fm":
            raise ImportError("no module named fm")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", blocked)
    with pytest.raises(ImportError, match="pip install rna-fm"):
        rnafm_embed.load_model()
