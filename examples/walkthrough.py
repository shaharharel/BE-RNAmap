"""Walkthrough: from processed positions to a ranked off-target panel.

This is the notebook source. It is kept as a plain script with cell markers so
that it stays readable in review and in version control; build the .ipynb with

    jupytext --to notebook examples/walkthrough.py

or simply run it:

    python examples/walkthrough.py

It uses the simulated demo universe, so it runs in a couple of minutes with no
genome download. Every step is the one the real pipeline runs; only the input
is simulated. See docs/reproduction.md for the measured-data path.
"""
# %% [markdown]
# # BE-RNAmap walkthrough
#
# Base editors deaminate RNA at positions nobody asked them to. This notebook
# takes processed positions, trains the model with held-out genes, and turns the
# predictions into a ranked panel whose enrichment can be read directly.
#
# Five steps: load, inspect, train, score, evaluate.

# %%
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
if not (ROOT / "berrnamap").exists():
    ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from berrnamap.io import Universe
from berrnamap.panel import editing_index, gene_index, panel_enrichment
from berrnamap.train import EDIT_THRESHOLD, fit_oof

DEMO = ROOT / "examples" / "demo_universe"

# %% [markdown]
# ## 1. Get a universe
#
# A *universe* is every position of the right base that is covered deeply enough
# to call, with its features and its measured editing rate. Here we generate a
# simulated one. For measured data, `pipeline/` produces a directory in exactly
# this layout.

# %%
if not DEMO.exists():
    print("building the demo universe (about a minute of RNA folding) ...")
    subprocess.run([sys.executable, str(ROOT / "examples/make_demo_universe.py"),
                    "--out", str(DEMO), "--positions", "3000", "--with-rnafm"],
                   check=True, cwd=ROOT)

universe = Universe(DEMO)
print(f"{len(universe):,} positions over {len(set(universe.genes))} genes")
print(f"hand block {universe.hand.shape}, RNA-FM block {universe.rnafm.shape}")

# %% [markdown]
# ## 2. Look at the labels before modelling anything
#
# The editing index is coverage-weighted: a position read 400 times counts for
# forty times more than one read 10 times. That is deliberate, and it is why a
# mean of per-position rates is the wrong summary.

# %%
meta = universe.meta
global_index = editing_index(meta.ed_t, meta.cov_t)
print(f"global editing index      {global_index:.3f}%")
print(f"mean of per-position rate {100 * meta.rate_t.mean():.3f}%  <- not the index")
print(f"positions above {100 * EDIT_THRESHOLD:.0f}% edited: "
      f"{100 * (meta.target > EDIT_THRESHOLD).mean():.1f}%")

genes = gene_index(meta).sort_values("index", ascending=False)
print("\nmost edited genes by index:")
print(genes.head(5).to_string(index=False))

# %% [markdown]
# ## 3. Train with genes held out
#
# Folds are grouped by gene, so no position is scored by a model that saw
# another position from the same gene. Positions in a gene share coverage and
# sequence context; splitting on positions instead would leak and inflate every
# number that follows.
#
# `fit_oof` returns one prediction per position, each from the fold that held
# its gene out.

# %%
oof = fit_oof(
    "motif",                      # swap for "berrnamap" with real RNA-FM features
    universe.inputs_for("motif"),
    universe.target,
    universe.genes,
    loss="logmse",                # "focal" for ADAR constructs; see docs
    epochs=20,
    batch_size=256,
    device="cpu",
    progress=lambda f, n_tr, n_te: print(f"  fold {f}: trained {n_tr}, scored {n_te}"),
)
print(f"\nscored {np.isfinite(oof).sum():,} of {len(oof):,} positions")

# %% [markdown]
# ## 4. Rank, and ask what the ranking is worth
#
# The model only orders positions. The index of a panel is computed from
# observed reads alone, so enrichment means: if you looked only at these
# positions, how much more editing would you see than across the whole universe?
#
# Two controls decide whether that number means anything. Ranking by coverage
# shows what read depth alone buys, and random selection gives the 1.0 floor.

# %%
scored = meta[["gene", "cov_t", "ed_t"]].copy()
scored["pred"] = oof

enrichment = panel_enrichment(scored, "pred", seed=0)
print(enrichment[["k_percent", "n_selected", "model_index", "model_enrichment",
                  "model_enrichment_lo", "model_enrichment_hi",
                  "coverage_enrichment", "random_enrichment",
                  "model_burden_percent"]].to_string(index=False))

# %% [markdown]
# Read the table as follows. `model_enrichment` above 1 with an interval that
# excludes 1 means the ranking carries real information.
# `coverage_enrichment` near 1 means that information is not just read depth.
# `random_enrichment` near 1 confirms the floor is where it should be.
# `model_burden_percent` is the share of all observed editing the panel captures,
# which is what matters if the panel is going to be sequenced.

# %%
top = enrichment[enrichment.k_percent == 5.0].iloc[0]
verdict = "beats" if top.model_enrichment_lo > 1.0 else "does not beat"
print(f"At a 5% panel: {top.model_enrichment:.2f}x enrichment "
      f"[{top.model_enrichment_lo:.2f}, {top.model_enrichment_hi:.2f}], "
      f"capturing {top.model_burden_percent:.1f}% of all editing.")
print(f"The interval {verdict} the random floor.")
print(f"Coverage alone would give {top.coverage_enrichment:.2f}x.")

# %% [markdown]
# ## 5. Where to go next
#
# * `docs/reproduction.md` runs this on measured data, from SRA accessions.
# * `pipeline/` holds the six stages that turn reads into a universe.
# * `train/run_oof.py` is this notebook as a command-line tool.
# * `analysis/` aggregates per-position scores to genes and scores hotspot recovery.
#
# A caution on this notebook specifically: the universe is simulated from a
# motif rule, so it shows that the machinery works, not how well the model
# performs. It is not a model comparison, and the arms are not comparable here,
# since the RNA-FM block in the demo is a stand-in with no pretrained
# information in it.
