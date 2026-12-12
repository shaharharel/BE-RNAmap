"""The sample sheets must agree with the manifest and with the paper's corpus.

These are the tests that would catch a run being dropped, duplicated or
reassigned between conditions, which would silently change every label the
pipeline produces downstream.
"""
import re

import pytest

from berrnamap.datasets import (
    CONDITIONS, EDITOR_TYPES, SHEET_COLUMNS, distinct_runs, load_all_sample_sheets,
    load_manifest, load_sample_sheet, runs_for,
)

# The corpus as the paper describes it.
N_DATASETS = 14
N_PROJECTS = 9
N_TREATED_LIBRARIES = 52
N_UNTREATED_LIBRARIES = 43

manifest = load_manifest()
sheets = load_all_sample_sheets()


def test_manifest_has_the_reported_number_of_datasets():
    assert len(manifest) == N_DATASETS


def test_manifest_covers_the_reported_number_of_projects():
    assert manifest.bioproject.nunique() == N_PROJECTS


def test_every_manifest_row_has_a_sample_sheet():
    for project in manifest.bioproject.unique():
        assert not load_sample_sheet(project).empty


@pytest.mark.parametrize("row", manifest.to_dict("records"),
                         ids=lambda r: f"{r['bioproject']}-{r['construct']}")
def test_sheet_counts_match_the_manifest(row):
    """Treated and control counts per construct are the paper's."""
    sheet = load_sample_sheet(row["bioproject"])
    sel = sheet[sheet.construct == row["construct"]]
    treated = (sel.condition == "treated").sum()
    control = (sel.condition == "control").sum()
    assert treated == row["n_treated"]
    assert control == row["n_control"]


def test_treated_library_total_matches_the_paper():
    assert (sheets.condition == "treated").sum() == N_TREATED_LIBRARIES


def test_distinct_untreated_runs_match_the_paper():
    """Controls are shared across constructs, so count distinct runs, not rows."""
    controls = sheets[sheets.condition == "control"].run_accession.nunique()
    assert controls == N_UNTREATED_LIBRARIES


def test_distinct_runs_split_cleanly_into_treated_and_untreated():
    assert len(distinct_runs()) == N_TREATED_LIBRARIES + N_UNTREATED_LIBRARIES


def test_no_run_is_both_treated_and_control():
    """A run serving as its own control would make every delta meaningless."""
    by_condition = sheets.groupby("run_accession").condition.nunique()
    assert by_condition.max() == 1, sorted(by_condition[by_condition > 1].index)


def test_sheets_have_the_declared_schema():
    assert list(sheets.columns) == SHEET_COLUMNS


def test_conditions_are_from_the_closed_set():
    assert set(sheets.condition) <= set(CONDITIONS)


def test_editor_types_are_from_the_closed_set():
    assert set(sheets.editor_type) <= set(EDITOR_TYPES)
    assert set(manifest.editor_type) <= set(EDITOR_TYPES)


def test_run_accessions_are_well_formed():
    assert all(re.fullmatch(r"[SED]RR\d{5,}", r) for r in sheets.run_accession)


def test_bioprojects_are_well_formed():
    assert all(re.fullmatch(r"PRJNA\d+", p) for p in sheets.bioproject)


def test_each_sheet_only_holds_its_own_project():
    for project in sheets.bioproject.unique():
        assert set(load_sample_sheet(project).bioproject) == {project}


def test_deaminase_is_consistent_for_a_construct_within_a_project():
    grouped = sheets.groupby(["bioproject", "construct"]).deaminase.nunique()
    assert grouped.max() == 1


def test_manifest_and_sheets_agree_on_deaminase():
    merged = manifest.merge(
        sheets[["bioproject", "construct", "deaminase", "editor_type"]].drop_duplicates(),
        on=["bioproject", "construct"], suffixes=("_manifest", "_sheet"))
    assert len(merged) == N_DATASETS
    assert (merged.deaminase_manifest == merged.deaminase_sheet).all()
    assert (merged.editor_type_manifest == merged.editor_type_sheet).all()


def test_every_construct_has_at_least_one_treated_and_one_control():
    counts = sheets.groupby(["bioproject", "construct"]).condition.value_counts().unstack(fill_value=0)
    assert (counts["treated"] > 0).all()
    assert (counts["control"] > 0).all()


def test_replicates_are_numbered_from_one_without_gaps():
    for _, group in sheets.groupby(["bioproject", "construct", "condition"]):
        assert sorted(group.replicate) == list(range(1, len(group) + 1))


def test_runs_for_returns_the_expected_counts():
    assert len(runs_for("PRJNA414340", "REPAIRv1", "treated")) == 1
    assert len(runs_for("PRJNA498063", "BE3", "treated")) == 13


def test_runs_for_rejects_an_unknown_construct():
    with pytest.raises(KeyError, match="not in"):
        runs_for("PRJNA414340", "ABEmax")


def test_missing_sheet_names_what_is_available():
    with pytest.raises(FileNotFoundError, match="PRJNA498063"):
        load_sample_sheet("PRJNA000000")


def test_adar_projects_are_the_three_reported_ones():
    adar = set(sheets[sheets.editor_type == "ADAR"].bioproject)
    assert adar == {"PRJNA414340", "PRJNA1112529", "PRJNA1393754"}
