#!/usr/bin/env python3
"""_lib.py -- shared backbone for the Table 6-9 one-liner reproduction analyses.

DESIGN (PI-specified): every Table 6-9 analysis is a one-liner that consumes the SAME shared,
leakage-free held-out-gene OOF predictions artifact PER EDITOR:

    columns = [chrom, pos, gene, oof_pred, cov_t, rate_t]

`load_preds()` normalizes whatever prediction column a committed parquet ships (oof_pred / pred /
pred_rate / oof) to the canonical `oof_pred`, so the SAME loader accepts:
  * the interim committed OOF (reproduce/_data/{abe,cbe}_persite_oof.parquet, reproduce/out/infer_adar_ms_oofpred.parquet)
  * the canonical full-universe OOF when it lands (uni_<P>_..._fulluni_oofpred.parquet, cols chrom/pos/oof_pred
    -- which must first be joined to gene/cov_t/rate_t; see build_shared_preds.py).

The metric/null engine is REUSED verbatim from experiments/phase6_followups/lib_controls.py
(matched_null_indices, gene_block_bootstrap, cochran_armitage, partial_spearman, _decile) so the
reproduced numbers come from the exact same code path as the manuscript's source-of-truth p*.py runs.

Annotation resolver: analyses that need an external DB (FASTA, refGene, ClinVar VCF, gnomAD AF, OncoKB,
COSMIC-CMC/CGC, AlphaMissense, phyloP bigWig, RepeatMasker) probe a list of candidate paths + an env var.
If none exist, the analysis emits a documented BLOCKER (needed path + GCS/URL source) instead of a
fabricated number, and the reproduction check marks those cells `blocked` (non-failing, like retrain-pending).
"""
from __future__ import annotations
import json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPRODUCE = os.path.dirname(HERE)
REPO = os.path.dirname(REPRODUCE)
PHASE6 = os.path.join(REPO, "experiments", "phase6_followups")
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
PREDS_DIR = os.path.join(HERE, "_preds"); os.makedirs(PREDS_DIR, exist_ok=True)

# reuse the phase6 control backbone verbatim (matched null / gene-block bootstrap / trend tests)
sys.path.insert(0, PHASE6)
import lib_controls as C   # noqa: E402

# ---------------------------------------------------------------------------------------------
# shared predictions artifact
# ---------------------------------------------------------------------------------------------
CANON = ["chrom", "pos", "gene", "oof_pred", "cov_t", "rate_t"]
# committed interim OOF per editor (the framework is built + tested against these TODAY).
# Swap --preds to the canonical full-universe OOF when the GPU run lands.
DEFAULT_PREDS = {
    "CBE": os.path.join(REPRODUCE, "_data", "cbe_persite_oof.parquet"),
    "ABE": os.path.join(REPRODUCE, "_data", "abe_persite_oof.parquet"),
    "ADAR": os.path.join(REPRODUCE, "out", "infer_adar_ms_oofpred.parquet"),
}
# cross-study TEST preds (observed rate + own in-distribution pred) for the specificity transfer rows.
CROSS_TEST = {
    "CBE": os.path.join(REPO, "data", "phase6", "cbe603291_persite_oof.parquet"),   # 498063 -> 603291
    "ABE": os.path.join(REPO, "data", "phase6", "abe660634_persite_oof.parquet"),   # 565401 -> 660634
}
_PRED_PRIORITY = ["oof_pred", "pred", "pred_rate", "oof"]


def _norm_pred_col(df: pd.DataFrame) -> pd.DataFrame:
    for c in _PRED_PRIORITY:
        if c in df.columns:
            if c != "oof_pred":
                df = df.rename(columns={c: "oof_pred"})
            return df
    raise KeyError(f"no prediction column among {_PRED_PRIORITY} in {list(df.columns)}")


def load_preds(path: str, editor: str, min_cov: int = 10, require_delta_check: bool = True) -> pd.DataFrame:
    """Load the shared OOF artifact into the canonical schema, cov>=min_cov, chrom as str.

    If the artifact is a bare full-universe pred (chrom/pos/oof_pred only, no gene/cov_t/rate_t),
    it is joined to the per-editor meta shards (uni_<P>/meta_*.parquet) to attach them -- this is the
    path the canonical fulluni OOF will take. ADAR is a treated-minus-control delta universe."""
    df = pd.read_parquet(path)
    df = _norm_pred_col(df)
    if not {"gene", "cov_t", "rate_t"}.issubset(df.columns):
        df = _attach_meta(df, editor)
    df["chrom"] = df["chrom"].astype(str)
    # The interim ADAR focal artifact carries a PLACEHOLDER cov_t=1 (curated site set, not a full covered
    # universe); a cov>=min_cov filter would empty it. Skip the filter when coverage is degenerate (<=1),
    # noting it. The canonical full-universe OOF has real coverage and is filtered normally.
    if float(df["cov_t"].max()) > 1:
        df = df[df["cov_t"] >= min_cov].reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)
    # ADAR delta-universe guard: only meaningful on a FULL covered universe (real coverage). The interim
    # focal artifact is a curated edited-site set (high per-site ER, placeholder cov), so skip it there.
    if require_delta_check and editor == "ADAR" and len(df) and float(df["cov_t"].max()) > 1:
        g = 100 * (df.rate_t * df.cov_t).sum() / max(df.cov_t.sum(), 1)
        assert g < 0.5, f"ADAR global {g:.3f}% not a delta universe"
    return df[CANON]


def _attach_meta(df: pd.DataFrame, editor: str) -> pd.DataFrame:
    import glob
    P = {"CBE": "uni_PRJNA498063", "ABE": "uni_PRJNA565401_ABEmax", "ADAR": "uni_PRJNA1112529"}[editor]
    mdir = os.path.join(REPO, "experiments", "phase4_arch", "out", P)
    files = sorted(glob.glob(os.path.join(mdir, "meta_*.parquet")))
    if not files:
        raise FileNotFoundError(f"fulluni preds lack gene/cov_t/rate_t and meta shards absent: {mdir}")
    m = pd.concat([pd.read_parquet(f, columns=["chrom", "pos", "gene", "cov_t", "rate_t"]) for f in files],
                  ignore_index=True)
    m["chrom"] = m["chrom"].astype(str); df["chrom"] = df["chrom"].astype(str)
    return m.merge(df[["chrom", "pos", "oof_pred"]], on=["chrom", "pos"], how="inner")


# ---------------------------------------------------------------------------------------------
# annotation resolver + blocker plumbing
# ---------------------------------------------------------------------------------------------
def resolve(name: str, env: str, candidates: list[str]):
    """Return the first existing path among $env then candidates, else None."""
    p = os.environ.get(env)
    if p and os.path.exists(p):
        return p
    for c in candidates:
        c = os.path.expanduser(c)
        if os.path.exists(c):
            return c
    return None


# canonical needed-annotation registry: name -> (env var, [local candidates], source string for the blocker note)
ANNOT = {
    "FASTA": ("FASTA", ["~/ref/hg38/hg38.fa", os.path.join(REPO, "data", "ref", "hg38.fa")],
              "hg38 reference FASTA (+.fai). UCSC hgdownload goldenPath/hg38/bigZips/hg38.fa.gz"),
    "REFGENE": ("REFGENE", ["~/ref/hg38/refGene.txt", os.path.join(REPO, "data", "ref", "refGene.txt")],
                "UCSC refGene.txt (hg38 database/refGene.txt.gz)"),
    "AM": ("AM", ["~/refext/AlphaMissense_hg38.tsv.gz", os.path.join(REPO, "data", "external", "AlphaMissense_hg38.tsv.gz")],
           "AlphaMissense_hg38.tsv.gz (+.tbi) from Zenodo 8360242"),
    "CLINVAR": ("CLINVAR", ["~/refext/clinvar_GRCh38.vcf.gz", os.path.join(REPO, "data", "external", "clinvar_GRCh38.vcf.gz")],
                "ClinVar GRCh38 per-variant VCF (NCBI ftp)"),
    "GNOMAD_DIR": ("GNOMAD_DIR", [os.path.join(REPO, "data", "external", "gnomad")],
                   "compact per-chrom gnomad_af_chr*.tsv.gz (chrom,pos,ref,alt,AF), built from gnomAD v4 exomes"),
    "ONCOKB": ("ONCOKB", [os.path.join(REPO, "data", "phase6", "oncokb_allAnnotatedVariants.txt"),
                          "~/refext/oncokb_allAnnotatedVariants.txt"],
               "OncoKB allAnnotatedVariants.txt (licensed, registration required)"),
    "ONCOKB_GENELIST": ("ONCOKB_TSV", [os.path.join(REPO, "data", "phase6", "oncokb_cancerGeneList.tsv")],
                        "OncoKB cancerGeneList.tsv (TSG/Oncogene flags)"),
    "CGC": ("CGC_TSV", [os.path.join(REPO, "data", "phase6", "Cosmic_CancerGeneCensus_v104_GRCh38.tsv.gz")],
            "COSMIC Cancer Gene Census v104 GRCh38 (licensed, COSMIC login required)"),
    "CMC": ("CMC", [os.path.join(REPO, "data", "phase6", "CancerMutationCensus_AllData_v104_GRCh38.tsv.gz"),
                    os.path.join(REPO, "data", "phase6", "CancerMutationCensus_AllData_v104_GRCh37.tsv.gz")],
            "COSMIC CancerMutationCensus_AllData v104 (licensed, COSMIC download)"),
    "PHYLOP": ("PHYLOP", ["~/refext/hg38.phyloP100way.bw", os.path.join(REPO, "data", "external", "hg38.phyloP100way.bw")],
               "hg38.phyloP100way.bw (UCSC goldenPath/hg38/phyloP100way/hg38.phyloP100way.bw)"),
    "RMSK": ("RMSK", [os.path.join(REPO, "data", "phase6", "rmsk.txt.gz"), "~/refext/rmsk.txt.gz"],
             "UCSC RepeatMasker rmsk.txt.gz (hgdownload goldenPath/hg38/database/rmsk.txt.gz; auto-downloadable)"),
    "STOP": ("STOP_CSV", [os.path.join(REPRODUCE, "_data", "consequential_stop_deliverable.csv"),
                          os.path.join(REPO, "data", "phase6", "consequential_stop_deliverable.csv")],
             "genome-verified premature-stop deliverable CSV (committed under reproduce/_data/)"),
}


def need(name: str):
    """Resolve a registered annotation; return (path_or_None, blocker_dict_or_None)."""
    env, cands, src = ANNOT[name]
    p = resolve(name, env, cands)
    if p:
        return p, None
    return None, {"annotation": name, "env": env, "needed_source": src,
                  "checked": [os.path.expanduser(c) for c in cands]}


BLOCKED = {"status": "blocked"}


def emit(script: str, editor: str, table: str, cells: dict, blockers: list = None, meta: dict = None,
         label: str = None):
    """Write out/<script>_<label or editor>.json with the manuscript-keyed cells + any blockers.

    `label` names one construct when the same editor chemistry is run over several of them
    (the fourteen-construct sweep); it only changes the filename and an extra payload key."""
    payload = {"script": script, "editor": editor, "table": table,
               "cells": cells, "blockers": blockers or [], "meta": meta or {}}
    if label and label != editor:
        payload["construct"] = label
    path = os.path.join(OUT, f"{script}_{label or editor}.json")
    json.dump(payload, open(path, "w"), indent=2, default=str)
    print(f"[{script}/{editor}] -> {path}")
    if blockers:
        for b in blockers:
            print(f"  BLOCKER: {b.get('annotation','?')} needed -- {b.get('needed_source','?')}")
    return payload
