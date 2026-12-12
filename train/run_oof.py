"""Train BE-RNAmap on one construct and write its out-of-fold predictions.

    python train/run_oof.py --features data/features/REPAIRv1 \
        --arm berrnamap --loss focal --out-dir results/REPAIRv1

Five models are trained, each holding out a fifth of the genes, and every
position is scored by the one model that never saw its gene. The concatenated
predictions are the out-of-fold ranking all reported metrics are computed from.

Writes:
    oof_predictions.parquet   one row per position, with the prediction
    panel_enrichment.csv      enrichment of the top-K panels against controls
    config.json, fold*.pt     training parameters, if --save-checkpoints

Training a full universe needs a GPU. Pass --device cuda; the single-modality
arms are small enough to train on CPU for a construct of a few hundred thousand
positions.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from berrnamap.io import Universe  # noqa: E402
from berrnamap.model import ARMS  # noqa: E402
from berrnamap.panel import panel_enrichment  # noqa: E402
from berrnamap.train import (  # noqa: E402
    BATCH_SIZE, EDIT_THRESHOLD, EPOCHS, SEED, TRAIN_CAP, fit_oof,
)

log = logging.getLogger("train")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True, type=Path,
                    help="shard directory from pipeline/06_featurize.py")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--arm", default="berrnamap", choices=list(ARMS))
    ap.add_argument("--loss", default="logmse", choices=["logmse", "focal"],
                    help="logmse for TadA and APOBEC editors, focal for ADAR")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--train-cap", type=int, default=TRAIN_CAP)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--save-checkpoints", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    universe = Universe(args.features, require_rnafm=(args.arm in ("berrnamap", "rnafm")))
    target = universe.target
    genes = universe.genes
    edited = (target > EDIT_THRESHOLD).astype(np.int64)

    log.info("%s: %d positions, %d genes, %.3f%% edited above %.0f%%",
             args.features.name, len(universe), len(set(genes)),
             100 * edited.mean(), 100 * EDIT_THRESHOLD)
    if edited.sum() == 0:
        raise SystemExit(f"no position exceeds the {EDIT_THRESHOLD} edited "
                         f"threshold; the folds cannot be stratified")
    log.info("arm=%s loss=%s device=%s epochs=%d batch=%d cap=%d seed=%d",
             args.arm, args.loss, args.device, args.epochs, args.batch_size,
             args.train_cap, args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    oof = fit_oof(
        args.arm, universe.inputs_for(args.arm), target, genes,
        loss=args.loss, edited=edited,
        ckpt_dir=str(args.out_dir) if args.save_checkpoints else None,
        seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
        train_cap=args.train_cap, device=args.device,
        progress=lambda f, n_tr, n_te: log.info(
            "  fold %d trained on %d, scored %d", f, n_tr, n_te),
    )
    log.info("training finished in %.0fs", time.time() - started)

    preds = universe.meta[["gene", "chrom", "pos", "cov_t", "ed_t"]].copy()
    preds["pred"] = oof
    preds.to_parquet(args.out_dir / "oof_predictions.parquet", index=False)

    enrichment = panel_enrichment(preds, "pred", seed=args.seed)
    enrichment.to_csv(args.out_dir / "panel_enrichment.csv", index=False)

    json.dump({"arm": args.arm, "loss": args.loss, "seed": args.seed,
               "epochs": args.epochs, "batch_size": args.batch_size,
               "train_cap": args.train_cap, "n_positions": int(len(universe)),
               "n_genes": int(len(set(genes))), "features": str(args.features)},
              open(args.out_dir / "run_config.json", "w"), indent=2)

    log.info("wrote %s", args.out_dir)
    with pd.option_context("display.width", 200):
        log.info("panel enrichment:\n%s", enrichment[
            ["k_percent", "n_selected", "model_index", "model_enrichment",
             "coverage_enrichment", "random_enrichment"]].to_string(index=False))


if __name__ == "__main__":
    main()
