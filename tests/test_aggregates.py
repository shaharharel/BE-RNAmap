"""Tests for reading the published aggregate-results archive.

None of these touch the network. They build a small archive with the same
structure as the deposit, a manifest with the same columns and the same
availability statuses, and check the accessor against it. The one property
worth stating plainly: a manifest row for a conceptual figure holds a
description where a data file would go, so reading it must fail with an
explanation rather than try to open prose as a path.
"""
import csv
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from berrnamap.aggregates import Aggregates, _extract_safely

MANIFEST_COLUMNS = ["manuscript_reference", "file_path", "description",
                    "availability_status", "notes"]

ROWS = [
    ("--", "README.md", "Package description.", "deposited_source_data", ""),
    ("--", "MANIFEST.csv", "This inventory.", "deposited_source_data", ""),
    ("Figure 1", "Schematic of the method, no underlying measurements.",
     "Conceptual figure.", "conceptual_no_underlying_data", ""),
    ("Figure 2", "source_data/figure_02.csv", "Enrichment per construct.",
     "deposited_source_data", ""),
    ("Figure 3", "source_data/figure_03_transfer_summary.csv",
     "Group medians only.", "aggregate_summary_only", ""),
    ("Supplementary Table S1", "supplementary_tables/table_s01.csv",
     "Panel performance.", "deposited_source_data", ""),
    ("Supplementary Table S2", "supplementary_tables/table_s02.csv",
     "Extraction validation.", "deposited_source_data", ""),
    ("Supplementary Table S3", "Printed in the supplementary information.",
     "Tabulated in the manuscript.", "in_manuscript_supplementary_information", ""),
]

FILES = {
    "source_data/figure_02.csv": "construct,enrichment\nABEmax,31.91\nBE4max,9.55\n",
    "source_data/figure_03_transfer_summary.csv": "group,median_auroc\nendo,0.71\n",
    "supplementary_tables/table_s01.csv": "construct,auroc\nABEmax,0.7675\n",
    "supplementary_tables/table_s02.csv": "construct,sites\nABEmax,4255\n",
}

DICTIONARY = ("file_name,column_name,description,unit,data_type,"
              "missing_value_definition\n"
              "figure_02.csv,enrichment,Panel index over global index.,fold,"
              "float,not applicable\n")


def write_archive(root: Path) -> Path:
    """Lay out a copy of the deposit's structure under ``root``."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / "MANIFEST.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(MANIFEST_COLUMNS)
        writer.writerows(ROWS)
    (root / "DATA_DICTIONARY.csv").write_text(DICTIONARY)
    (root / "README.md").write_text("Aggregate results.\n")
    for relative, body in FILES.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    return root


@pytest.fixture
def archive(tmp_path):
    return Aggregates(write_archive(tmp_path / "BE-RNAmap-research-data"))


def test_a_directory_without_a_manifest_is_rejected(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="MANIFEST.csv"):
        Aggregates(tmp_path / "empty")


def test_table_returns_the_deposited_rows(archive):
    frame = archive.table(1)
    assert list(frame.columns) == ["construct", "auroc"]
    assert frame.loc[0, "auroc"] == pytest.approx(0.7675)


def test_figure_returns_the_deposited_rows(archive):
    frame = archive.figure(2)
    assert frame.loc[0, "enrichment"] == pytest.approx(31.91)


def test_a_conceptual_figure_explains_itself_instead_of_opening_prose(archive):
    # The manifest's file_path column holds a description for these rows. Reading
    # it as a path would raise a confusing FileNotFoundError naming a sentence.
    with pytest.raises(KeyError) as caught:
        archive.figure(1)
    message = str(caught.value)
    assert "conceptual_no_underlying_data" in message
    assert "no deposited data" in message


def test_a_table_printed_only_in_the_manuscript_is_refused(archive):
    with pytest.raises(KeyError, match="in_manuscript_supplementary_information"):
        archive.table(3)


def test_an_absent_reference_is_refused(archive):
    with pytest.raises(KeyError, match="not in the archive manifest"):
        archive.table(99)


def test_a_manifest_row_pointing_at_a_missing_file_is_refused(tmp_path):
    root = write_archive(tmp_path / "archive")
    (root / "supplementary_tables" / "table_s01.csv").unlink()
    with pytest.raises(FileNotFoundError, match="table_s01.csv"):
        Aggregates(root).table(1)


def test_status_reports_the_archive_s_own_wording(archive):
    assert archive.status("Figure 2") == "deposited_source_data"
    assert archive.status("Figure 3") == "aggregate_summary_only"
    assert archive.status("Figure 1") == "conceptual_no_underlying_data"


def test_has_data_separates_notes_from_files(archive):
    assert archive.has_data("Figure 2")
    assert archive.has_data("Figure 3")       # summary values, but still values
    assert not archive.has_data("Figure 1")
    assert not archive.has_data("Supplementary Table S3")


def test_listings_cover_every_reference_and_drop_the_package_rows(archive):
    assert archive.figures() == [1, 2, 3]
    assert archive.tables() == [1, 2, 3]
    assert "--" not in archive.references()


def test_deposited_only_drops_the_rows_that_carry_no_values(archive):
    assert archive.figures(deposited_only=True) == [2, 3]
    assert archive.tables(deposited_only=True) == [1, 2]


def test_an_aggregate_summary_is_readable_and_not_mistaken_for_complete(archive):
    # Figure 3 deposits group medians rather than the per-record values, which is
    # a different thing from a complete deposit and is reported as such.
    assert archive.status("Figure 3") == "aggregate_summary_only"
    assert len(archive.figure(3)) == 1


def test_the_data_dictionary_is_exposed(archive):
    assert "enrichment" in set(archive.data_dictionary.column_name)


def test_fetch_reuses_an_extracted_copy_without_the_network(tmp_path):
    write_archive(tmp_path / "cache" / "BE-RNAmap-research-data")
    # A URL that would fail if it were ever opened.
    agg = Aggregates.fetch(cache_dir=tmp_path / "cache", url="http://127.0.0.1:0/none")
    assert agg.table(1).loc[0, "construct"] == "ABEmax"


def test_fetch_finds_a_manifest_at_the_cache_root_too(tmp_path):
    write_archive(tmp_path / "cache")
    agg = Aggregates.fetch(cache_dir=tmp_path / "cache", url="http://127.0.0.1:0/none")
    assert agg.figures() == [1, 2, 3]


def test_repr_counts_what_the_manifest_describes(archive):
    assert "tables=3" in repr(archive)
    assert "figures=3" in repr(archive)


def test_extraction_refuses_an_entry_that_escapes_the_target(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as handle:
        handle.writestr("../escaped.csv", "a,b\n1,2\n")
    with zipfile.ZipFile(bad) as handle:
        with pytest.raises(ValueError, match="escapes the archive"):
            _extract_safely(handle, tmp_path / "target")
    assert not (tmp_path / "escaped.csv").exists()


def test_extraction_refuses_an_absolute_entry(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as handle:
        handle.writestr("/etc/planted.csv", "a\n1\n")
    with zipfile.ZipFile(bad) as handle:
        with pytest.raises(ValueError, match="escapes the archive"):
            _extract_safely(handle, tmp_path / "target")


def test_extraction_accepts_an_ordinary_archive(tmp_path):
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as handle:
        handle.writestr("BE-RNAmap-research-data/MANIFEST.csv",
                        ",".join(MANIFEST_COLUMNS) + "\n")
    target = tmp_path / "target"
    with zipfile.ZipFile(good) as handle:
        _extract_safely(handle, target)
    assert (target / "BE-RNAmap-research-data" / "MANIFEST.csv").exists()
