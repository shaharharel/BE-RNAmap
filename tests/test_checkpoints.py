"""Tests for loading parameters written by the research code.

The modules were renamed for this release, so a checkpoint from the research
code has to be translated before it will load. The research checkpoints
themselves are not distributed, so these tests synthesise one: they build the
current model, rename its parameters back to the old scheme, and require that
loading the result reproduces the original model exactly. That is the property
that matters, and it can be checked without the private files.
"""
import numpy as np
import pytest
import torch

from berrnamap.checkpoints import (LEGACY_RENAMES, is_legacy, load_checkpoint,
                                   translate_key, translate_state_dict)
from berrnamap.model import make_model

# The inverse of the release rename, used to age a current checkpoint backwards.
TO_LEGACY = [
    ("embed.rnafm.", "emb.tr."),
    ("embed.contact.", "emb.tc."),
    ("embed.hand.", "emb.tm."),
    ("embed.cnn.", "emb.cnn."),
    (".norm1.", ".ln1."),
    (".norm2.", ".ln2."),
]


def to_legacy_names(state_dict):
    """Rewrite a current state dict into the research code's naming."""
    out = {}
    for key, value in state_dict.items():
        new = key
        for current, legacy in TO_LEGACY:
            if current.startswith("."):
                new = new.replace(current, legacy)
            elif new.startswith(current):
                new = legacy + new[len(current):]
                break
        if new.startswith("norm."):
            new = "ln." + new[len("norm."):]
        out[new] = value
    return out


@pytest.fixture
def legacy_checkpoint(tmp_path):
    """A checkpoint that looks exactly like one the research code wrote."""
    torch.manual_seed(0)
    model = make_model("berrnamap", "cpu")
    path = tmp_path / "legacy_fold0.pt"
    torch.save(to_legacy_names(model.state_dict()), path)
    return path, model


def test_the_fixture_really_produces_legacy_names(legacy_checkpoint):
    """Guard the test's own premise: if this drifts, the rest proves nothing."""
    path, _ = legacy_checkpoint
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert is_legacy(state)
    assert any(k.startswith("emb.tr.") for k in state)
    assert any(".ln1." in k for k in state)
    assert not any(k.startswith("embed.") for k in state)


def test_current_checkpoints_are_not_mistaken_for_legacy():
    model = make_model("berrnamap", "cpu")
    assert not is_legacy(model.state_dict())


def test_translation_is_exhaustive_and_shape_preserving(legacy_checkpoint):
    path, model = legacy_checkpoint
    state = torch.load(path, map_location="cpu", weights_only=False)
    translated = translate_state_dict(state)
    expected = model.state_dict()
    assert set(translated) == set(expected)
    for key in expected:
        assert translated[key].shape == expected[key].shape


def test_legacy_checkpoint_loads_strictly(legacy_checkpoint):
    path, _ = legacy_checkpoint
    model = load_checkpoint(path, "berrnamap", "cpu")
    assert model.training is False


def test_loaded_parameters_are_bit_identical_to_the_original(legacy_checkpoint):
    """The rename must be nominal: every tensor survives unchanged."""
    path, original = legacy_checkpoint
    loaded = load_checkpoint(path, "berrnamap", "cpu")
    a, b = original.state_dict(), loaded.state_dict()
    assert set(a) == set(b)
    for key in a:
        assert torch.equal(a[key], b[key]), key


def test_predictions_are_bit_identical_after_translation(legacy_checkpoint):
    """The property that actually matters to a reviewer reusing a checkpoint."""
    path, original = legacy_checkpoint
    loaded = load_checkpoint(path, "berrnamap", "cpu")
    original.eval()
    rng = np.random.default_rng(0)
    rnafm = torch.tensor(rng.standard_normal((32, 2560)), dtype=torch.float32)
    hand = torch.tensor(rng.standard_normal((32, 93)), dtype=torch.float32)
    contact = torch.tensor((rng.random((32, 51, 51)) > 0.9).astype(np.float32))
    with torch.no_grad():
        before = original(rnafm, hand, contact)
        after = loaded(rnafm, hand, contact)
    assert torch.equal(before, after)


def test_checkpoints_written_by_this_repo_still_load(tmp_path):
    torch.manual_seed(1)
    model = make_model("berrnamap", "cpu")
    path = tmp_path / "fold0.pt"
    torch.save(model.state_dict(), path)
    loaded = load_checkpoint(path, "berrnamap", "cpu")
    for key, value in model.state_dict().items():
        assert torch.equal(value, loaded.state_dict()[key])


def test_wrapped_checkpoints_are_unwrapped(tmp_path):
    """Some writers nest the tensors under a key alongside other state."""
    torch.manual_seed(2)
    model = make_model("berrnamap", "cpu")
    path = tmp_path / "wrapped.pt"
    torch.save({"model": model.state_dict(), "epoch": 20, "loss": 0.1}, path)
    loaded = load_checkpoint(path, "berrnamap", "cpu")
    for key, value in model.state_dict().items():
        assert torch.equal(value, loaded.state_dict()[key])


def test_a_partial_checkpoint_is_refused(tmp_path):
    """Loading must not leave some layers randomly initialised."""
    model = make_model("berrnamap", "cpu")
    state = model.state_dict()
    del state[next(iter(state))]
    path = tmp_path / "partial.pt"
    torch.save(state, path)
    with pytest.raises(RuntimeError):
        load_checkpoint(path, "berrnamap", "cpu")


def test_a_checkpoint_for_another_arm_is_refused(tmp_path):
    """Arm mismatch must fail loudly, not load a few matching tensors."""
    torch.manual_seed(3)
    path = tmp_path / "motif.pt"
    torch.save(make_model("motif", "cpu").state_dict(), path)
    with pytest.raises(RuntimeError):
        load_checkpoint(path, "berrnamap", "cpu")


def test_an_empty_file_is_refused(tmp_path):
    path = tmp_path / "empty.pt"
    torch.save({}, path)
    with pytest.raises(ValueError, match="no parameter tensors"):
        load_checkpoint(path, "berrnamap", "cpu")


def test_translation_never_collides():
    """Two distinct old names must never map onto one new name."""
    seen = {}
    model = make_model("berrnamap", "cpu")
    for key in to_legacy_names(model.state_dict()):
        new = translate_key(key)
        assert new not in seen, (key, seen.get(new))
        seen[new] = key


def test_unknown_keys_pass_through_unchanged():
    assert translate_key("cls") == "cls"
    assert translate_key("head.weight") == "head.weight"


def test_every_documented_rename_is_exercised(legacy_checkpoint):
    """If a rename is in the map, some real parameter must use it."""
    path, _ = legacy_checkpoint
    state = torch.load(path, map_location="cpu", weights_only=False)
    for old in LEGACY_RENAMES:
        if old.startswith("."):
            assert any(old in k for k in state), old
        else:
            assert any(k.startswith(old) for k in state), old
