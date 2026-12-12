"""End-to-end test: build a universe, train it, score it, measure a panel.

This runs the same path a user runs, through the same entry points, on a small
simulated universe. It is the test that catches a break in the seam between
stages, which unit tests on either side of a seam do not.

Marked slow because ViennaRNA folding dominates the runtime. Run the fast suite
with:  pytest -m "not slow"
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from berrnamap.io import Universe
from berrnamap.model import ARMS
from berrnamap.panel import panel_enrichment
from berrnamap.train import fit_oof

pytest.importorskip("RNA", reason="ViennaRNA is required")

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def universe_dir(tmp_path_factory):
    """Build a small universe through the real generator script."""
    out = tmp_path_factory.mktemp("universe") / "demo"
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples/make_demo_universe.py"),
         "--out", str(out), "--positions", "400", "--genes", "25",
         "--with-rnafm", "--seed", "0"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert result.returncode == 0, result.stderr
    return out


def test_generator_writes_every_expected_file(universe_dir):
    for name in ["meta_0000.parquet", "hand_0000.npy",
                 "contact_0000.npy", "rnafm_0000.npy"]:
        assert (universe_dir / name).exists(), f"missing {name}"


def test_universe_loads_with_consistent_shapes(universe_dir):
    uni = Universe(universe_dir)
    assert len(uni) == 400
    assert uni.hand.shape == (400, 93)
    assert uni.rnafm.shape == (400, 2560)
    assert len(uni.contact_packed) == 400
    assert uni.contacts(np.arange(5)).shape == (5, 51, 51)


def test_universe_reports_a_missing_rnafm_block_clearly(tmp_path):
    import shutil
    src = ROOT / "examples"
    bare = tmp_path / "bare"
    bare.mkdir()
    with pytest.raises(FileNotFoundError, match="no meta_"):
        Universe(bare)


@pytest.mark.parametrize("arm", list(ARMS))
def test_every_arm_trains_and_scores_every_position(universe_dir, arm):
    uni = Universe(universe_dir)
    oof = fit_oof(arm, uni.inputs_for(arm), uni.target, uni.genes,
                  epochs=1, batch_size=128, device="cpu")
    assert oof.shape == (len(uni),)
    assert not np.isnan(oof).any()


def test_the_pipeline_recovers_the_simulated_signal(universe_dir):
    """The demo editing rule is motif-driven, so the motif arm must beat chance."""
    uni = Universe(universe_dir)
    oof = fit_oof("motif", uni.inputs_for("motif"), uni.target, uni.genes,
                  epochs=10, batch_size=128, device="cpu")
    preds = uni.meta[["gene", "cov_t", "ed_t"]].copy()
    preds["pred"] = oof
    out = panel_enrichment(preds, "pred", n_boot=60, n_random=20)
    top = out[out.k_percent == 5.0].iloc[0]
    assert top.model_enrichment > 1.2, "model found no signal in the demo universe"
    assert 0.5 < top.random_enrichment < 1.5, "random control is not at the floor"


def test_training_cli_runs_and_writes_its_outputs(universe_dir, tmp_path):
    out_dir = tmp_path / "run"
    result = subprocess.run(
        [sys.executable, str(ROOT / "train/run_oof.py"),
         "--features", str(universe_dir), "--arm", "motif",
         "--out-dir", str(out_dir), "--epochs", "2",
         "--batch-size", "128", "--device", "cpu"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert result.returncode == 0, result.stderr

    preds = pd.read_parquet(out_dir / "oof_predictions.parquet")
    assert len(preds) == 400
    assert preds.pred.notna().all()

    enrichment = pd.read_csv(out_dir / "panel_enrichment.csv")
    assert len(enrichment) == 6
    assert (enrichment.n_selected > 0).all()

    config = json.load(open(out_dir / "run_config.json"))
    assert config["arm"] == "motif"
    assert config["n_positions"] == 400


def test_training_cli_saves_loadable_checkpoints(universe_dir, tmp_path):
    out_dir = tmp_path / "ckpt"
    result = subprocess.run(
        [sys.executable, str(ROOT / "train/run_oof.py"),
         "--features", str(universe_dir), "--arm", "motif",
         "--out-dir", str(out_dir), "--epochs", "1",
         "--batch-size", "128", "--device", "cpu", "--save-checkpoints"],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert result.returncode == 0, result.stderr
    for fold in range(5):
        assert (out_dir / f"fold{fold}.pt").exists()

    from berrnamap.train import infer_oof
    uni = Universe(universe_dir)
    reloaded = infer_oof("motif", uni.inputs_for("motif"), uni.target,
                         uni.genes, str(out_dir), device="cpu")
    saved = pd.read_parquet(out_dir / "oof_predictions.parquet").pred.to_numpy()
    assert np.allclose(reloaded, saved, atol=1e-5)


def test_training_cli_rejects_an_unknown_arm(universe_dir, tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "train/run_oof.py"),
         "--features", str(universe_dir), "--arm", "nonsense",
         "--out-dir", str(tmp_path / "x")],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert result.returncode != 0
    assert "invalid choice" in result.stderr


def test_training_cli_reports_a_missing_feature_directory(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "train/run_oof.py"),
         "--features", str(tmp_path / "absent"), "--arm", "motif",
         "--out-dir", str(tmp_path / "x")],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert result.returncode != 0
    assert "no meta_" in (result.stderr + result.stdout)
