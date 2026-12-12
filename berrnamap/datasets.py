"""Access to the dataset manifest and per-project sample sheets.

``datasets.csv`` lists the fourteen editor-study datasets the paper reports, one
row per construct, with the number of treated and untreated libraries each uses.
Alongside it, one CSV per BioProject assigns every sequencing run to a construct
and a condition.

Controls are often shared: in several studies one set of untreated libraries
serves every construct in that study. Those runs therefore appear once per
construct in the sample sheets, which is why the control counts sum to more than
the number of distinct untreated runs.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

SHEET_DIR = Path(__file__).resolve().parent.parent / "pipeline" / "sample_sheets"
MANIFEST = SHEET_DIR / "datasets.csv"

SHEET_COLUMNS = ["run_accession", "bioproject", "construct", "deaminase",
                 "editor_type", "condition", "replicate"]
EDITOR_TYPES = ("ABE", "CBE", "ADAR")
CONDITIONS = ("treated", "control")


def load_manifest() -> pd.DataFrame:
    """The fourteen reported datasets, one row per construct."""
    return pd.read_csv(MANIFEST)


def load_sample_sheet(bioproject: str) -> pd.DataFrame:
    """Run-level assignments for one BioProject."""
    path = SHEET_DIR / f"{bioproject}.csv"
    if not path.exists():
        available = ", ".join(sorted(p.stem for p in SHEET_DIR.glob("PRJNA*.csv")))
        raise FileNotFoundError(f"no sample sheet for {bioproject}; have {available}")
    return pd.read_csv(path)


def load_all_sample_sheets() -> pd.DataFrame:
    """Every run-level assignment across all projects."""
    frames = [pd.read_csv(p) for p in sorted(SHEET_DIR.glob("PRJNA*.csv"))]
    return pd.concat(frames, ignore_index=True)


def runs_for(bioproject: str, construct: str, condition: str | None = None):
    """Run accessions for one construct, optionally restricted to a condition."""
    sheet = load_sample_sheet(bioproject)
    sel = sheet[sheet.construct == construct]
    if sel.empty:
        have = ", ".join(sorted(sheet.construct.unique()))
        raise KeyError(f"{construct!r} is not in {bioproject}; have {have}")
    if condition is not None:
        if condition not in CONDITIONS:
            raise ValueError(f"condition must be one of {CONDITIONS}")
        sel = sel[sel.condition == condition]
    return sel.run_accession.tolist()


def distinct_runs() -> set[str]:
    """Every distinct sequencing run the study uses, counting shared controls once."""
    return set(load_all_sample_sheets().run_accession)
