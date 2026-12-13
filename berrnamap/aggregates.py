"""Access to the published aggregate-results archive.

The numbers behind the paper's figures and tables are deposited at Zenodo, not
held here. This module fetches that archive on demand, caches it locally and
exposes its contents as data frames. Nothing it downloads is committed to this
repository, and the cache directory is ignored by git.

    from berrnamap.aggregates import Aggregates
    agg = Aggregates.fetch()
    agg.table(5)        # Supplementary Table S5
    agg.figure(2)       # the values behind Figure 2

The archive carries its own manifest mapping each figure and table to the file
supporting it, together with a data dictionary defining every column. Both are
exposed here rather than restated, so this module cannot drift from the deposit.
"""
from __future__ import annotations

import io
import os
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DOI = "10.5281/zenodo.25137527"
RECORD = "25137527"
ARCHIVE = "BE-RNAmap-research-data-v1.1.0.zip"
URL = f"https://zenodo.org/records/{RECORD}/files/{ARCHIVE}?download=1"
DEFAULT_CACHE = Path(os.environ.get("BERNAMAP_AGGREGATE_CACHE",
                                   Path.home() / ".cache" / "be-rnamap" / "aggregates"))
USER_AGENT = "be-rnamap/1.0 (+https://github.com/shaharharel/BE-RNAmap)"

# Rows of the manifest that describe the package rather than a figure or table.
_NON_REFERENCE = {"--", ""}


class Aggregates:
    """The deposited aggregate results, read from a local copy of the archive."""

    def __init__(self, root):
        self.root = Path(root)
        manifest = self.root / "MANIFEST.csv"
        if not manifest.exists():
            raise FileNotFoundError(
                f"{self.root} does not look like the research-data archive: no "
                "MANIFEST.csv. Use Aggregates.fetch() to download it.")
        self.manifest = pd.read_csv(manifest)
        self.data_dictionary = pd.read_csv(self.root / "DATA_DICTIONARY.csv")

    # ---- obtaining the archive -------------------------------------------

    @classmethod
    def fetch(cls, cache_dir=None, url: str = URL, force: bool = False):
        """Download and extract the archive, or reuse an extracted copy.

        Set ``BERNAMAP_AGGREGATE_CACHE`` to choose where it lands. Point
        ``cache_dir`` at an existing extracted copy to work offline.
        """
        cache = Path(cache_dir or DEFAULT_CACHE)
        root = cls._extracted_root(cache)
        if root is not None and not force:
            return cls(root)

        cache.mkdir(parents=True, exist_ok=True)
        if force and cache.exists():
            for child in cache.iterdir():
                shutil.rmtree(child) if child.is_dir() else child.unlink()

        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = response.read()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            _extract_safely(archive, cache)

        root = cls._extracted_root(cache)
        if root is None:
            raise RuntimeError(f"archive extracted to {cache} but no MANIFEST.csv was found")
        return cls(root)

    @staticmethod
    def _extracted_root(cache: Path):
        """The directory holding MANIFEST.csv, whether or not the zip nested it."""
        if not cache.exists():
            return None
        if (cache / "MANIFEST.csv").exists():
            return cache
        for child in sorted(cache.iterdir()):
            if child.is_dir() and (child / "MANIFEST.csv").exists():
                return child
        return None

    # ---- lookups ----------------------------------------------------------

    # Statuses that mean the manifest row carries a note, not a data file.
    _NO_DATA = {"conceptual_no_underlying_data", "outside_public_archive_scope",
                "in_manuscript_supplementary_information"}

    def _path_for(self, reference: str) -> Path:
        rows = self.manifest[self.manifest.manuscript_reference.astype(str).str.strip()
                             == reference]
        if rows.empty:
            raise KeyError(f"{reference!r} is not in the archive manifest")
        status = str(rows.iloc[0].availability_status).strip()
        relative = str(rows.iloc[0].file_path).strip()
        if status in self._NO_DATA:
            raise KeyError(
                f"{reference!r} has no deposited data: the archive records it as "
                f"{status!r} ({relative})")
        if not relative or relative in _NON_REFERENCE:
            raise KeyError(f"{reference!r} has no data file in the archive")
        path = self.root / relative
        if not path.exists():
            raise FileNotFoundError(f"manifest lists {relative}, which is missing")
        return path

    def has_data(self, reference: str) -> bool:
        """True if the archive deposits values for this figure or table."""
        return self.status(reference) not in self._NO_DATA

    def table(self, number: int) -> pd.DataFrame:
        """Supplementary Table S``number`` as deposited."""
        return pd.read_csv(self._path_for(f"Supplementary Table S{number}"))

    def figure(self, number: int) -> pd.DataFrame:
        """The deposited values behind main Figure ``number``."""
        return pd.read_csv(self._path_for(f"Figure {number}"))

    def status(self, reference: str) -> str:
        """The archive's own availability status for a figure or table."""
        rows = self.manifest[self.manifest.manuscript_reference.astype(str).str.strip()
                             == reference]
        if rows.empty:
            raise KeyError(f"{reference!r} is not in the archive manifest")
        return str(rows.iloc[0].availability_status).strip()

    def references(self):
        """Every figure and table the manifest describes, in manifest order."""
        refs = (self.manifest.manuscript_reference.astype(str).str.strip())
        return [r for r in refs if r not in _NON_REFERENCE]

    def tables(self, deposited_only: bool = False):
        """Supplementary table numbers in the archive, sorted."""
        return self._numbers(r"Supplementary Table S(\d+)", "Supplementary Table S",
                             deposited_only)

    def figures(self, deposited_only: bool = False):
        """Main figure numbers in the archive, sorted."""
        return self._numbers(r"Figure (\d+)", "Figure ", deposited_only)

    def _numbers(self, pattern, prefix, deposited_only):
        out = []
        for reference in self.references():
            match = re.fullmatch(pattern, reference)
            if not match:
                continue
            if deposited_only and not self.has_data(reference):
                continue
            out.append(int(match.group(1)))
        return sorted(out)

    def __repr__(self):
        return (f"Aggregates(root={self.root}, tables={len(self.tables())}, "
                f"figures={len(self.figures())})")


def _extract_safely(archive: zipfile.ZipFile, target: Path):
    """Extract without letting a crafted entry escape the target directory."""
    target = target.resolve()
    for member in archive.infolist():
        name = member.filename
        if name.startswith("/") or ".." in Path(name).parts:
            raise ValueError(f"refusing to extract {name!r}: path escapes the archive")
        destination = (target / name).resolve()
        if target not in destination.parents and destination != target:
            raise ValueError(f"refusing to extract {name!r}: path escapes the archive")
    archive.extractall(target)
