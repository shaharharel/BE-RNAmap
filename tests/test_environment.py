"""Tests for the installed environment itself.

These catch a class of problem the rest of the suite cannot see. Once pytest has
imported numpy, importing torch succeeds even in an environment where importing
torch first would abort the process, so a suite that passes says nothing about
whether a user's own script will run. These tests start fresh interpreters.
"""
import subprocess
import sys

import pytest


def run_in_fresh_interpreter(code: str):
    return subprocess.run([sys.executable, "-c", code],
                          capture_output=True, text=True, timeout=300)


def test_importing_torch_first_does_not_abort():
    """Two OpenMP runtimes in one process abort with OMP Error #15.

    pip's torch bundles its own libomp, and conda's llvm-openmp arrives with the
    scientific stack. If both load, `import torch` dies before any user code
    runs. environment.yml takes torch from conda-forge to keep this to one
    runtime; this test is what keeps that decision honest.
    """
    result = run_in_fresh_interpreter("import torch; print(torch.__version__)")
    assert "OMP" not in result.stderr, result.stderr[:600]
    assert result.returncode == 0, (result.returncode, result.stderr[:600])


@pytest.mark.parametrize("module", ["torch", "RNA", "pysam", "numpy", "sklearn"])
def test_each_dependency_imports_on_its_own(module):
    result = run_in_fresh_interpreter(f"import {module}")
    assert result.returncode == 0, (module, result.stderr[:400])


@pytest.mark.parametrize("order", [
    "import torch, RNA, pysam",
    "import RNA, torch, pysam",
    "import pysam, RNA, torch",
])
def test_import_order_does_not_matter(order):
    """A package that only works when imported third is a latent failure."""
    result = run_in_fresh_interpreter(order)
    assert result.returncode == 0, (order, result.stderr[:400])


def test_the_package_imports_without_the_scientific_stack_first():
    result = run_in_fresh_interpreter(
        "import berrnamap.model, berrnamap.train, berrnamap.panel, "
        "berrnamap.baselines, berrnamap.checkpoints")
    assert result.returncode == 0, result.stderr[:600]
