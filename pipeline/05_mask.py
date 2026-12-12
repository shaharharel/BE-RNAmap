"""Stage 5: remove common SNP and Alu positions from per-construct labels.

Two genomic features masquerade as editing and are masked by position:

  Common SNPs   A germline A/G polymorphism looks exactly like an A-to-I edit in
                RNA. Masking is direction-aware where the SNP file carries ref
                and alt: only an A>G SNP can be confused with an A-to-I edit, and
                only a C>T SNP with a C-to-U edit.
  Alu elements  Alu repeats are the dominant substrate of endogenous ADAR
                editing. Leaving them in would credit the editor with signal the
                cell produces on its own.

    python pipeline/05_mask.py --in data/labels/REPAIRv1.parquet \
        --out data/labels/REPAIRv1.masked.parquet \
        --snp reference/dbsnp_common.tsv.gz \
        --alu reference/rmsk_sine_alu.bed.gz --edit A>G

Both resource files are fetched by pipeline/fetch_reference.sh.
"""
from __future__ import annotations
import argparse, gzip, json, os
import numpy as np
import pandas as pd


def _open(p):
    return gzip.open(p, "rt") if p.endswith(".gz") else open(p)


def load_snp_positions(path, edit_alt=None):
    """Return set('chrom:pos'). If edit_alt given and the file has ref/alt, keep only SNPs whose
    alt == edit_alt (direction-aware: a C>T edit is only confounded by a C/T germline SNP)."""
    keep = set()
    with _open(path) as f:
        for line in f:
            if not line or line[0] in "#\n":
                continue
            t = line.rstrip("\n").split("\t")
            if len(t) < 2:
                continue
            chrom, pos = t[0], t[1]
            if edit_alt and len(t) >= 4:
                alt = t[3].upper()
                if edit_alt.upper() not in alt.split(","):
                    continue
            keep.add(f"{chrom}:{int(pos)}")
    return keep


def load_alu_intervals(path):
    """Return {chrom: (starts[sorted], ends)} for half-open 0-based BED intervals."""
    by = {}
    with _open(path) as f:
        for line in f:
            if not line or line[0] in "#\n" or line.startswith("track"):
                continue
            t = line.rstrip("\n").split("\t")
            if len(t) < 3:
                continue
            by.setdefault(t[0], []).append((int(t[1]), int(t[2])))
    out = {}
    for c, ivs in by.items():
        ivs.sort()
        starts = np.array([a for a, _ in ivs], dtype=np.int64)
        ends = np.array([b for _, b in ivs], dtype=np.int64)
        out[c] = (starts, ends)
    return out


def alu_hits(chrom, pos0, alu):
    """Boolean mask: is each 0-based pos inside any Alu interval on its chrom."""
    hit = np.zeros(len(pos0), dtype=bool)
    for c in np.unique(chrom):
        if c not in alu:
            continue
        starts, ends = alu[c]
        idx = np.where(chrom == c)[0]
        p = pos0[idx]
        j = np.searchsorted(starts, p, side="right") - 1     # last interval starting <= p
        ok = (j >= 0) & (p < ends[np.clip(j, 0, len(ends) - 1)])
        hit[idx[ok]] = True
    return hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--snp", default=None)
    ap.add_argument("--alu", default=None)
    ap.add_argument("--edit", default=None, help="e.g. C>T or A>G (direction-aware SNP masking)")
    ap.add_argument("--pos-base", type=int, choices=[0, 1], default=1, help="parquet pos coordinate base")
    a = ap.parse_args()
    df = pd.read_parquet(a.inp)
    n0 = len(df)
    chrom = df["chrom"].astype(str).values
    pos1 = df["pos"].astype(np.int64).values + (1 if a.pos_base == 0 else 0)   # 1-based for SNP key
    pos0 = pos1 - 1                                                             # 0-based for BED

    drop = np.zeros(n0, dtype=bool)
    n_snp = n_alu = 0
    if a.snp:
        alt = a.edit.split(">")[1] if a.edit and ">" in a.edit else None
        snp = load_snp_positions(a.snp, edit_alt=alt)
        key = np.char.add(np.char.add(chrom, ":"), pos1.astype(str))
        m = np.fromiter((k in snp for k in key), dtype=bool, count=n0)
        drop |= m; n_snp = int(m.sum())
    if a.alu:
        m = alu_hits(chrom, pos0, load_alu_intervals(a.alu))
        drop |= m; n_alu = int(m.sum())

    out = df[~drop].reset_index(drop=True)
    out.to_parquet(a.out, index=False)
    stats = {"n_in": n0, "n_out": len(out), "n_masked": int(drop.sum()),
             "n_snp": n_snp, "n_alu": n_alu, "edit": a.edit,
             "snp": os.path.basename(a.snp) if a.snp else None,
             "alu": os.path.basename(a.alu) if a.alu else None}
    json.dump(stats, open(a.out + ".maskstats.json", "w"), indent=2)
    print(f"[mask] {n0:,} -> {len(out):,}  (SNP {n_snp:,} + Alu {n_alu:,} = {int(drop.sum()):,} masked)  -> {a.out}")


if __name__ == "__main__":
    main()
