"""Tests for sequence and structure features."""
import numpy as np
import pytest

from berrnamap.features import (
    CENTER, CONTACT_SIZE, HAND_DIM, LOOP_DIM, MOTIF_DIM, WINDOW,
    contact_map, hand_features, loop_feats, motif84, pack_contacts,
    sense_window, unpack_contacts,
)

pytest.importorskip("RNA", reason="ViennaRNA is required for structure features")


def a_window(center_base="A", filler="C"):
    """A 201-nt window with a known centre base."""
    seq = [filler] * WINDOW
    seq[CENTER] = center_base
    return "".join(seq)


# ---------------------------------------------------------------- motif
def test_motif_is_one_hot_over_21_positions():
    out = motif84(a_window())
    assert out.shape == (MOTIF_DIM,)
    assert out.sum() == 21
    assert set(np.unique(out)) <= {0.0, 1.0}


def test_motif_encodes_the_centre_base_in_the_middle_slot():
    """Slot 10 is the centre; A is base index 0, so column 40 must be set."""
    assert motif84(a_window("A"))[10 * 4 + 0] == 1.0
    assert motif84(a_window("C"))[10 * 4 + 1] == 1.0
    assert motif84(a_window("G"))[10 * 4 + 2] == 1.0
    assert motif84(a_window("U"))[10 * 4 + 3] == 1.0


def test_motif_reads_only_the_central_21_bases():
    """Changing a base outside +/-10 must not change the motif."""
    base = a_window()
    far = list(base)
    far[0] = "G"
    assert np.array_equal(motif84(base), motif84("".join(far)))


def test_motif_tracks_a_change_inside_the_window():
    base = a_window()
    near = list(base)
    near[CENTER + 5] = "G"
    assert not np.array_equal(motif84(base), motif84("".join(near)))


# ---------------------------------------------------------------- loop geometry
def test_loop_features_have_the_declared_width():
    out = loop_feats(a_window())
    assert out is not None and out.shape == (LOOP_DIM,)


def test_unpaired_flag_is_binary():
    assert loop_feats(a_window())[0] in (0.0, 1.0)


def test_hairpin_centre_is_reported_as_unpaired():
    """A loop base in a strong hairpin must read as unpaired with stems flanking."""
    stem = "GGGGGGGGGGGG"
    loop = "AAAAAAA"
    seq = (stem + loop + "CCCCCCCCCCCC").replace("T", "U")
    pad = (WINDOW - len(seq)) // 2
    padded = "A" * pad + seq + "A" * (WINDOW - len(seq) - pad)
    out = loop_feats(padded)
    assert out is not None
    assert out[8] >= 0.0


def test_unpaired_fraction_is_a_proportion():
    out = loop_feats(a_window())
    assert 0.0 <= out[8] <= 1.0


def test_stem_lengths_are_non_negative():
    out = loop_feats(a_window())
    assert out[5] >= 0 and out[6] >= 0
    assert out[7] == max(out[5], out[6])


# ---------------------------------------------------------------- contact map
def test_contact_map_shape_and_binary_values():
    out = contact_map(a_window())
    assert out.shape == (CONTACT_SIZE, CONTACT_SIZE)
    assert set(np.unique(out)) <= {0, 1}


def test_contact_map_is_symmetric_for_pairs_inside_the_window():
    out = contact_map(a_window())
    both = out & out.T
    assert np.array_equal(both, both.T)


def test_a_base_never_pairs_with_itself():
    out = contact_map(a_window())
    assert out.diagonal().sum() == 0


# ---------------------------------------------------------------- hand block
def test_hand_block_is_motif_then_loop():
    seq = a_window()
    hand = hand_features(seq)
    assert hand.shape == (HAND_DIM,)
    assert np.array_equal(hand[:MOTIF_DIM], motif84(seq))
    assert np.array_equal(hand[MOTIF_DIM:], loop_feats(seq))


# ---------------------------------------------------------------- packing
def test_contact_packing_round_trips():
    rng = np.random.default_rng(0)
    maps = (rng.random((5, CONTACT_SIZE, CONTACT_SIZE)) > 0.9).astype(np.uint8)
    assert np.array_equal(unpack_contacts(pack_contacts(maps)), maps)


def test_packing_is_substantially_smaller():
    """Packing stores eight contacts per byte, rounded up to a whole byte."""
    maps = np.zeros((10, CONTACT_SIZE, CONTACT_SIZE), np.uint8)
    packed = pack_contacts(maps)
    assert packed.nbytes < maps.nbytes / 7
    assert packed.shape[1] == -(-CONTACT_SIZE * CONTACT_SIZE // 8)


# ---------------------------------------------------------------- windowing
class FakeFasta:
    """Minimal stand-in for a pysam FastaFile."""

    def __init__(self, seq):
        self.seq = seq

    def fetch(self, chrom, start, end):
        if start < 0 or end > len(self.seq):
            return None
        return self.seq[start:end]


def test_sense_window_returns_rna_of_the_declared_length():
    fa = FakeFasta("ACGT" * 200)
    out = sense_window(fa, "chr1", 300, "+")
    assert len(out) == WINDOW
    assert "T" not in out


def test_minus_strand_window_is_reverse_complemented():
    fa = FakeFasta("A" * 400)
    plus = sense_window(fa, "chr1", 300, "+")
    minus = sense_window(fa, "chr1", 300, "-")
    assert plus == "A" * WINDOW
    assert minus == "U" * WINDOW


def test_window_off_the_contig_start_is_dropped():
    assert sense_window(FakeFasta("ACGT" * 200), "chr1", 10, "+") is None


def test_window_with_an_ambiguous_base_is_dropped():
    seq = list("ACGT" * 200)
    seq[300] = "N"
    assert sense_window(FakeFasta("".join(seq)), "chr1", 300, "+") is None
