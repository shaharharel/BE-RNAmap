"""Shape and construction tests for the model arms."""
import numpy as np
import pytest
import torch

from berrnamap.model import ARMS, BERNAmap, ContactCNN, MLP, StructNet, make_model

BATCH = 7


def test_all_arms_build():
    for arm in ARMS:
        assert make_model(arm, torch.device("cpu")) is not None


def test_unknown_arm_is_rejected():
    with pytest.raises(ValueError, match="unknown arm"):
        make_model("not_an_arm", torch.device("cpu"))


@pytest.mark.parametrize("arm,width", [("motif", 84), ("rnafm", 640)])
def test_mlp_arms_return_one_value_per_row(arm, width):
    model = make_model(arm, torch.device("cpu"))
    out = model(torch.randn(BATCH, width))
    assert out.shape == (BATCH,)


def test_struct_arm_consumes_contact_map_and_loop_geometry():
    model = StructNet()
    out = model(torch.rand(BATCH, 51, 51), torch.randn(BATCH, 9))
    assert out.shape == (BATCH,)


def test_berrnamap_consumes_all_three_blocks():
    model = BERNAmap()
    out = model(torch.randn(BATCH, 2560), torch.randn(BATCH, 93), torch.rand(BATCH, 51, 51))
    assert out.shape == (BATCH,)


def test_berrnamap_builds_six_tokens_plus_cls():
    """Four RNA-FM poolings, one contact summary, one hand vector, one CLS."""
    model = BERNAmap()
    tokens = model.embed(torch.randn(BATCH, 2560), torch.randn(BATCH, 93),
                         torch.rand(BATCH, 51, 51))
    assert tokens.shape == (BATCH, 6, 128)


def test_contact_cnn_is_size_agnostic_in_batch():
    cnn = ContactCNN(64)
    assert cnn(torch.rand(3, 51, 51)).shape == (3, 64)
    assert cnn(torch.rand(1, 51, 51)).shape == (1, 64)


def test_mlp_is_deterministic_in_eval():
    model = MLP(84).eval()
    x = torch.randn(BATCH, 84)
    with torch.no_grad():
        assert torch.equal(model(x), model(x))


def test_berrnamap_gradients_reach_every_block():
    """A prediction must depend on all three input blocks, not just one."""
    model = BERNAmap()
    rnafm = torch.randn(BATCH, 2560, requires_grad=True)
    hand = torch.randn(BATCH, 93, requires_grad=True)
    contact = torch.rand(BATCH, 51, 51, requires_grad=True)
    model(rnafm, hand, contact).sum().backward()
    for name, tensor in [("rnafm", rnafm), ("hand", hand), ("contact", contact)]:
        assert tensor.grad is not None, f"no gradient reached {name}"
        assert np.abs(tensor.grad.numpy()).sum() > 0, f"zero gradient for {name}"
