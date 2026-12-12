"""Generate a small demonstration universe, for the walkthrough and the tests.

This is simulated data, not measured data. It exists so that the model code,
the training protocol and the panel metric can be exercised end to end in a
couple of minutes without downloading a genome or running the alignment
pipeline. No number produced from it appears in the paper.

What is real here is the machinery: sequences are folded by ViennaRNA and
featurized by berrnamap.features, exactly as the pipeline does for measured
positions. What is simulated is the editing: a position's rate is drawn from a
rule that favours a known motif, so a working model has something to find and a
broken one has nowhere to hide.

    python examples/make_demo_universe.py --out examples/demo_universe

The rule, for an A-to-I style editor: editing is more likely when the base
immediately 5' of the target is U and the target sits in an unpaired loop. Both
are properties the model must read out of the motif and structure blocks.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from berrnamap.features import (  # noqa: E402
    CENTER, WINDOW, contact_map, hand_features, pack_contacts,
)

RNAFM_DIM = 2560


def random_window(rng, target_base="A"):
    """A 201-nt window with the chosen base at the centre."""
    seq = rng.choice(list("ACGU"), WINDOW, p=[0.26, 0.24, 0.24, 0.26])
    seq[CENTER] = target_base
    return "".join(seq)


def simulate_rate(seq, hand, rng):
    """Editing propensity from a known motif-and-structure rule."""
    upstream_is_u = seq[CENTER - 1] == "U"
    unpaired = hand[84] > 0.5           # loop feature 0: centre is unpaired
    unpaired_fraction = hand[92]        # loop feature 8

    logit = -4.0
    logit += 1.8 * upstream_is_u
    logit += 1.1 * unpaired
    logit += 1.4 * unpaired_fraction
    logit += rng.normal(0, 0.6)
    propensity = 1 / (1 + np.exp(-logit))
    return float(np.clip(rng.beta(propensity * 6, (1 - propensity) * 60), 0, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("examples/demo_universe"))
    ap.add_argument("--positions", type=int, default=3000)
    ap.add_argument("--genes", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--with-rnafm", action="store_true",
                    help="add a stand-in RNA-FM block so the full model can run; "
                         "these are not real RNA-FM embeddings")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    rows, hands, contacts = [], [], []

    print(f"folding {args.positions} windows with ViennaRNA ...")
    attempts = 0
    while len(rows) < args.positions:
        attempts += 1
        seq = random_window(rng)
        hand = hand_features(seq)
        contact = contact_map(seq)
        if hand is None or contact is None:
            continue

        rate = simulate_rate(seq, hand, rng)
        coverage = int(rng.integers(10, 400))
        edited = int(round(coverage * rate))
        gene = f"GENE{rng.integers(0, args.genes):03d}"

        rows.append({"gene": gene, "chrom": "chrDEMO",
                     "pos": 1000 + len(rows) * 7, "strand": "+",
                     "cov_t": coverage, "ed_t": edited,
                     "rate_t": edited / coverage, "target": edited / coverage})
        hands.append(hand)
        contacts.append(contact)
        if len(rows) % 500 == 0:
            print(f"  {len(rows)}/{args.positions}")

    meta = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(args.out / "meta_0000.parquet", index=False)
    np.save(args.out / "hand_0000.npy", np.stack(hands).astype(np.float32))
    np.save(args.out / "contact_0000.npy", pack_contacts(np.stack(contacts)))

    if args.with_rnafm:
        # A deterministic stand-in: a linear image of the hand block plus noise,
        # so the full model has a 2560-wide block of the right shape to read.
        # These are NOT RNA-FM embeddings and carry no pretrained information.
        hand_matrix = np.stack(hands).astype(np.float32)
        projection = rng.normal(0, 0.3, (hand_matrix.shape[1], RNAFM_DIM)).astype(np.float32)
        stand_in = hand_matrix @ projection
        stand_in += rng.normal(0, 0.1, stand_in.shape).astype(np.float32)
        np.save(args.out / "rnafm_0000.npy", stand_in)

    edited_fraction = (meta.target > 0.01).mean()
    print(f"\nwrote {args.out}")
    print(f"  {len(meta)} positions over {meta.gene.nunique()} genes "
          f"({attempts} windows attempted)")
    print(f"  {100 * edited_fraction:.1f}% of positions edited above 1%")
    print(f"  global editing index {100 * meta.ed_t.sum() / meta.cov_t.sum():.3f}%")


if __name__ == "__main__":
    main()
