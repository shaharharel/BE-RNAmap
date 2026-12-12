"""Sequence and structure features for one candidate editing position.

Every position is described by a 201-nt window of the sense strand, centred on
the candidate base. Three feature blocks come out of that window:

    motif84   one-hot encoding of the central +/-10 bases, 21 positions x 4 bases
    loop9     ViennaRNA loop geometry around the centre, folded over the window
    contact   51x51 binary base-pair adjacency over the central +/-25 bases,
              folded over a 101-nt local window

The hand block the model consumes is motif84 followed by loop9, 93 columns in
all. The structure-only arm consumes the contact map and loop9.

Folding the 101-nt local window rather than the full 201-nt window is a
deliberate cost choice: ViennaRNA is cubic in sequence length, and the local
window is roughly seven times cheaper while covering the +/-25 region the
contact map reports.
"""
from __future__ import annotations

import numpy as np

WINDOW = 201
CENTER = 100
MOTIF_K = 10
CONTACT_RADIUS = 25
CONTACT_SIZE = 2 * CONTACT_RADIUS + 1
FOLD_RADIUS = 50
BASES = "ACGU"
_BASE_INDEX = {"A": 0, "C": 1, "G": 2, "U": 3, "T": 3}
_COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")

MOTIF_DIM = (2 * MOTIF_K + 1) * 4   # 84
LOOP_DIM = 9
HAND_DIM = MOTIF_DIM + LOOP_DIM     # 93


def sense_window(fasta, chrom: str, pos1: int, strand: str):
    """Fetch the 201-nt sense-strand window centred on a 1-based position.

    Returns None when the window runs off the contig or contains an ambiguous
    base, which is how uncallable positions are dropped. The sequence is
    returned as RNA, reverse-complemented for genes on the minus strand so that
    the model always sees the transcribed strand.
    """
    start = pos1 - 1 - CENTER
    if start < 0:
        return None
    seq = fasta.fetch(chrom, start, start + WINDOW)
    if seq is None or len(seq) != WINDOW:
        return None
    seq = seq.upper()
    if "N" in seq:
        return None
    if strand == "-":
        seq = seq.translate(_COMPLEMENT)[::-1]
    return seq.replace("T", "U")


def motif84(seq_rna: str) -> np.ndarray:
    """One-hot encode the central +/-10 bases."""
    out = np.zeros(MOTIF_DIM, np.float32)
    for slot, offset in enumerate(range(-MOTIF_K, MOTIF_K + 1)):
        base = seq_rna[CENTER + offset]
        if base in BASES:
            out[slot * 4 + BASES.index(base)] = 1.0
    return out


def _stem_length(structure: str, index: int, side: str) -> int:
    """Count consecutive paired bases running left or right from an index."""
    count = 0
    i = index
    if side == "left":
        while i >= 0 and structure[i] in "()":
            count += 1
            i -= 1
    else:
        while i < len(structure) and structure[i] in "()":
            count += 1
            i += 1
    return count


def loop_feats(seq_rna: str):
    """Nine loop-geometry descriptors of the centre base.

    Index 0 records whether the centre is unpaired, 1 to 4 describe the loop it
    sits in (size, distance to the nearer edge, offset from the loop midpoint,
    relative position), 5 to 7 the flanking stem lengths, and 8 the unpaired
    fraction over the central +/-10 bases. Returns None if folding fails.
    """
    import RNA
    loop = np.zeros(LOOP_DIM, np.float32)
    try:
        structure, _ = RNA.fold(seq_rna)
    except Exception:
        return None
    n = len(structure)
    unpaired = structure[CENTER] == "."
    loop[0] = float(unpaired)
    lo, hi = max(0, CENTER - 10), min(n, CENTER + 11)
    loop[8] = sum(1 for c in structure[lo:hi] if c == ".") / (hi - lo)

    if unpaired:
        left = CENTER - 1
        while left >= 0 and structure[left] == ".":
            left -= 1
        right = CENTER + 1
        while right < n and structure[right] == ".":
            right += 1
        loop_start = (left + 1) if left >= 0 else 0
        loop_end = (right - 1) if right < n else n - 1
        size = loop_end - loop_start + 1
        dist_left, dist_right = CENTER - loop_start, loop_end - CENTER
        loop[1] = size
        loop[2] = float(min(dist_left, dist_right))
        loop[3] = abs(CENTER - (loop_start + loop_end) / 2.0)
        loop[4] = dist_left / max(size - 1, 1)
        loop[5] = _stem_length(structure, left, "left")
        loop[6] = _stem_length(structure, right, "right")
    else:
        loop[5] = _stem_length(structure, CENTER, "left")
        loop[6] = _stem_length(structure, CENTER, "right")
    loop[7] = max(loop[5], loop[6])
    return loop


def contact_map(seq_rna: str):
    """51x51 binary base-pair adjacency over the central +/-25 bases.

    Folds the central 101 nt and records, for each of the 51 window slots, which
    other slot it pairs with. Pairs reaching outside the window are dropped, so
    the map is symmetric only for pairs wholly inside it.
    """
    import RNA
    seq = seq_rna.upper().replace("T", "U")
    local = seq[CENTER - FOLD_RADIUS:CENTER + FOLD_RADIUS + 1]
    try:
        dot, _ = RNA.fold(local)
    except Exception:
        return None
    pairs = RNA.ptable(dot)        # 1-indexed; pairs[i] == 0 means unpaired
    contact = np.zeros((CONTACT_SIZE, CONTACT_SIZE), np.uint8)
    origin = FOLD_RADIUS - CONTACT_RADIUS
    for slot in range(CONTACT_SIZE):
        local_pos = origin + slot
        partner = pairs[local_pos + 1] - 1
        if pairs[local_pos + 1] != 0 and origin <= partner < origin + CONTACT_SIZE:
            contact[slot, partner - origin] = 1
    return contact


def hand_features(seq_rna: str):
    """The 93-column hand block: motif84 followed by loop9."""
    loop = loop_feats(seq_rna)
    if loop is None:
        return None
    return np.concatenate([motif84(seq_rna), loop])


def pack_contacts(contacts: np.ndarray) -> np.ndarray:
    """Bit-pack contact maps for storage.

    The adjacency is binary, so a 51x51 map costs 326 packed bytes against 2601
    unpacked. On a multi-million-position universe that is the difference
    between a cache that fits on disk and one that does not.
    """
    flat = contacts.reshape(len(contacts), -1).astype(np.uint8)
    return np.packbits(flat, axis=1)


def unpack_contacts(packed: np.ndarray) -> np.ndarray:
    """Invert :func:`pack_contacts`."""
    bits = np.unpackbits(packed, axis=1)[:, :CONTACT_SIZE * CONTACT_SIZE]
    return bits.reshape(len(packed), CONTACT_SIZE, CONTACT_SIZE)
