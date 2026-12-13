#!/usr/bin/env python3
"""kmer14_sweep.py -- the model-free sequence/structure floor on all FOURTEEN constructs.

Supplementary Table S7 used to be computed on whichever per-position pools happened to be on disk
(eleven arms, including BE3/PRJNA603291, ABEmax/PRJNA660634, ABE8e/PRJNA660634 and AncBE4max, three
of which appear nowhere else in the manuscript, and missing every ADAR construct). This driver
recomputes it on the fourteen-construct corpus the rest of the paper reports, on each construct's
OWN scored universe: the germline-filtered prediction tables that Table S5 and Figure 8 are built
from. Same rows, same germline cut, same fold assignment, so the floor and the model it is a floor
for are directly comparable.

Per construct:
  trinuc / pentanuc   out-of-fold k-mer floor, enrichment of the top 0.1% over the global index.
                      The table is the coverage-weighted mean rate of the position's k-mer class,
                      fitted on the other folds' genes only (StratifiedGroupKFold(5), seed 0, the
                      published split), so a 1,024-cell 5-mer table cannot memorise the genes it
                      scores.
  preferred trinuc    the trinucleotide class with the highest coverage-weighted editing index,
                      among classes with at least MIN_CLASS positions. This is the deaminase motif
                      read off the data with no model and no panel.
  hairpin panel/bg    how much more often the top-0.1% OBSERVED positions sit in a hairpin loop of
                      the MFE fold than a background matched on both coverage decile and target
                      trinucleotide, which is structure beyond motif and beyond depth.
  het diagnostic      the share of rows, and of the observed panel, carrying a heterozygous-looking
                      rate (0.35 to 0.65). The universes are dbSNP-masked and cut at rate >= 0.9,
                      so this quantifies what germline background could still reach a panel ranked
                      on observed rate.

Strand is not a column of the prediction tables and is not needed as one: every universe row is a
target base ON THE GENE-SENSE STRAND, so the reference base at the position is the target base when
the host gene is on the plus strand and its complement when it is on the minus strand. That
recovers the strand exactly, and rows where neither holds (which should not exist) are dropped and
counted.

Usage:
  python kmer14_sweep.py --construct BE4max-A3A_660112
  python kmer14_sweep.py --all --jobs 7
  python kmer14_sweep.py --collect
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys
import numpy as np
import pandas as pd
import pysam
from sklearn.model_selection import StratifiedGroupKFold

# Where the inputs live. The original runs read them from fixed mount points; set
# BERNAMAP_DATA to the directory holding them, or set the per-input variable below.
DATA_ROOT = os.environ.get("BERNAMAP_DATA", os.path.expanduser("~/be-rnamap-data"))


SEED = 0
KS = (0.001, 0.005, 0.01, 0.05)
MIN_COV = 10
MIN_CLASS = 1000          # positions a trinucleotide needs before it can be called "preferred"
HAIR_HALF = 40            # 81-nt fold, as in hairpin_test.py
HAIR_N = 3000             # panel positions to fold, and as many matched
HET_LO, HET_HI = 0.35, 0.65
COMP = str.maketrans("ACGTN", "TGCAN")

PREDS = os.environ.get("PREDS", os.path.join(DATA_ROOT, "conseq14", "preds"))
FASTA = os.environ.get("FASTA", os.path.join(DATA_ROOT, "ref", "hg38.fa"))
OUT = os.environ.get("OUT", os.path.join(DATA_ROOT, "kmer14"))

# construct -> (display, accession, deaminase, target base)
# The fourteen of Supplementary Table S15, in the order that table lists them.
C = {
    "PRJNA498063":            ("BE3",                "PRJNA498063",  "rat APOBEC1",    "C"),
    "PRJNA565401_ABEmax":     ("ABEmax",             "PRJNA565401",  "TadA",           "A"),
    "RtABE_1112529":          ("ADAR2DD-E488Q",      "PRJNA1112529", "human ADAR2",    "A"),
    "RECODE_1393754":         ("MCP-ADAR1dd",        "PRJNA1393754", "human ADAR1",    "A"),
    "REPAIR_414340":          ("REPAIRv1",           "PRJNA414340",  "human ADAR2",    "A"),
    "PRJNA811343_ABE8e":      ("ABE8e",              "PRJNA811343",  "TadA",           "A"),
    "PRJNA811343_ABE9":       ("ABE9",               "PRJNA811343",  "TadA",           "A"),
    "PRJNA811343_ABE9.1":     ("ABE9.1",             "PRJNA811343",  "TadA",           "A"),
    "ABEmax_660112":          ("ABEmax",             "PRJNA660112",  "TadA",           "A"),
    "ABE8e_1086170":          ("ABE8e",              "PRJNA1086170", "TadA",           "A"),
    "BE4max_660112":          ("BE4max",             "PRJNA660112",  "rat APOBEC1",    "C"),
    "BE4max-A3A_660112":      ("BE4max-A3A(Y130F)",  "PRJNA660112",  "human APOBEC3A", "C"),
    "miniABEmax-V82G_565401": ("miniABEmax-V82G",    "PRJNA565401",  "TadA",           "A"),
    "E59A-V106W_660634":      ("ABEmax-E59A/V106W",  "PRJNA660634",  "TadA",           "A"),
}


def enrich(pred, rate, cov):
    """Coverage-weighted editing index of the top-K panel over the global index."""
    ed = rate * cov
    G = 100 * ed.sum() / max(cov.sum(), 1e-9)
    order = np.argsort(-pred)
    rows = []
    for k in KS:
        m = order[:max(1, int(k * len(pred)))]
        M = 100 * ed[m].sum() / max(cov[m].sum(), 1e-9)
        rows.append({"K": k * 100, "idx": round(float(M), 4),
                     "enr": round(float(M / max(G, 1e-9)), 3)})
    return round(float(G), 4), rows


def load(name):
    """The construct's scored universe, with sense strand and k-mer contexts attached."""
    disp, acc, deam, base = C[name]
    d = pd.read_parquet(os.path.join(PREDS, f"{name}.parquet"),
                        columns=["chrom", "pos", "gene", "cov_t", "rate_t"])
    d["chrom"] = d["chrom"].astype(str)
    d = d[d.cov_t >= MIN_COV].drop_duplicates(["chrom", "pos"]).reset_index(drop=True)
    fa = pysam.FastaFile(FASTA)
    comp = base.translate(COMP)

    strand = np.full(len(d), "?", dtype=object)
    ctx3 = np.empty(len(d), dtype=object)
    ctx5 = np.empty(len(d), dtype=object)
    for chrom, sub in d.groupby("chrom", sort=False):
        try:
            seq = fa.fetch(chrom).upper()
        except KeyError:
            continue
        for i, p in zip(sub.index.values, sub.pos.values):
            j = p - 1                                   # the tables are 1-based
            b = seq[j:j + 1]
            if b == base:
                st = "+"
            elif b == comp:
                st = "-"
            else:
                continue                                # not a target base: left as "?" and dropped
            strand[i] = st
            for half, out in ((1, ctx3), (2, ctx5)):
                w = seq[j - half:j + half + 1]
                if len(w) != 2 * half + 1 or "N" in w:
                    out[i] = None
                else:
                    out[i] = w.translate(COMP)[::-1] if st == "-" else w
    d["strand"] = strand
    d["ctx3"], d["ctx5"] = ctx3, ctx5
    off = int((d.strand == "?").sum())
    d = d[d.strand != "?"].reset_index(drop=True)
    return d, off, base


def windows(sub, half=HAIR_HALF):
    """Fold-ready sense-strand windows for a small subset of rows (panel or background)."""
    fa = pysam.FastaFile(FASTA)
    out = []
    for chrom, part in sub.groupby("chrom", sort=False):
        for p, st in zip(part.pos.values, part.strand.values):
            w = fa.fetch(chrom, max(0, p - 1 - half), p - 1 + half + 1).upper()
            if len(w) != 2 * half + 1 or "N" in w:
                out.append(None)
            else:
                out.append(w.translate(COMP)[::-1] if st == "-" else w)
    return out


def oof_kmer(ctx, rate, cov, genes, ybin):
    codes, uniq = pd.factorize(pd.Series(ctx).fillna("NA"))
    pred = np.zeros(len(ctx), np.float64)
    dummy = np.empty((len(ctx), 1), np.int8)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(dummy, ybin, genes):
        ed = rate[tr] * cov[tr]
        num = np.bincount(codes[tr], weights=ed, minlength=len(uniq))
        den = np.bincount(codes[tr], weights=cov[tr], minlength=len(uniq))
        tab = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        pred[te] = tab[codes[te]]
    return pred, len(uniq)


def loop_type(struct, i):
    """Classify position i of an MFE dot-bracket: stem, hairpin loop, other loop, exterior."""
    if struct[i] != ".":
        return "stem"
    L = struct.rfind("(", 0, i)
    R = struct.find(")", i)
    if L == -1 or R == -1:
        return "exterior"
    if "(" not in struct[i:R] and ")" not in struct[L:i]:
        return "hairpin"
    return "other_loop"


def fold_share(seqs):
    import RNA
    counts = {}
    for s in seqs:
        if s is None:
            continue
        st, _ = RNA.fold(s.replace("T", "U"))
        t = loop_type(st, HAIR_HALF)
        counts[t] = counts.get(t, 0) + 1
    n = max(sum(counts.values()), 1)
    return {k: round(v / n, 4) for k, v in counts.items()}, n


def one(name):
    disp, acc, deam, base = C[name]
    d, off_base, base = load(name)
    cov = d.cov_t.values.astype(float)
    rate = d.rate_t.values.astype(float)
    genes = d.gene.astype(str).values
    ybin = (rate > 0.01).astype(np.int64)
    res = {"name": name, "display": disp, "accession": acc, "deaminase": deam, "base": base,
           "sites": int(len(d)), "dropped_not_target_base": off_base,
           "germline_cut": "rate_t < 0.9 (applied upstream)", "min_cov": MIN_COV, "arms": {}}
    print(f"[{name}] {len(d):,} {base} sites (dropped {off_base} non-target)", flush=True)

    # --- out-of-fold k-mer floors -----------------------------------------------------------
    for label, col in (("trinuc", "ctx3"), ("pentanuc", "ctx5")):
        ctx = d[col].values
        bad = pd.isna(pd.Series(ctx)).values
        pred, nclass = oof_kmer(ctx, rate, cov, genes, ybin)
        pred[bad] = -1.0
        G, rows = enrich(pred, rate, cov)
        res["global_index"] = G
        res["arms"][label] = {"classes": int(nclass), "rows": rows, "no_seq": int(bad.sum())}
        print(f"  {label:9s} global {G}%  " + "  ".join(f"@{r['K']}%={r['enr']}x" for r in rows),
              flush=True)

    # --- preferred trinucleotide, model-free ------------------------------------------------
    t = pd.DataFrame({"tri": d.ctx3.values, "ed": rate * cov, "cov": cov}).dropna(subset=["tri"])
    g = t.groupby("tri").agg(ed=("ed", "sum"), cov=("cov", "sum"), n=("cov", "size"))
    g = g[g["n"] >= MIN_CLASS]
    # bracket access: g.cov would resolve to the pandas DataFrame.cov METHOD
    g["index"] = 100 * g["ed"] / g["cov"]
    g = g.sort_values("index", ascending=False)
    res["preferred_trinuc"] = str(g.index[0]) if len(g) else None
    res["trinuc_index_top5"] = {str(k): round(float(v), 4) for k, v in g["index"].head(5).items()}
    print(f"  preferred trinuc {res['preferred_trinuc']}  "
          + ", ".join(f"{k} {v:.3f}%" for k, v in res["trinuc_index_top5"].items()), flush=True)

    # --- heterozygous-looking share ---------------------------------------------------------
    k = max(1, int(0.001 * len(d)))
    obs_panel = d.nlargest(k, "rate_t")
    het = (rate >= HET_LO) & (rate <= HET_HI)
    hp = ((obs_panel.rate_t >= HET_LO) & (obs_panel.rate_t <= HET_HI)).values
    res["het_share_universe"] = round(float(het.mean()), 6)
    res["het_share_obs_panel"] = round(float(hp.mean()), 6)
    print(f"  het-looking: universe {100*het.mean():.4f}%  observed panel {100*hp.mean():.3f}%",
          flush=True)

    # --- hairpin panel vs matched background ------------------------------------------------
    # The hairpin panel is ranked on OBSERVED rate, so unlike the k-mer floor it is exposed to any
    # heterozygous germline site that survived the dbSNP mask. It is therefore computed twice: once
    # on the universe as it stands and once with the heterozygous-looking band removed from BOTH
    # the panel and the background. If the two agree the germline caveat is closed by measurement.
    for tag, dsub in (("hairpin", d), ("hairpin_nohet", d[~((rate >= HET_LO) & (rate <= HET_HI))])):
        dd = dsub.copy()
        dd["covdec"] = pd.qcut(dd.cov_t.rank(method="first"), 10, labels=False)
        kk = max(1, int(0.001 * len(dd)))
        pan = dd.nlargest(kk, "rate_t")
        if len(pan) > HAIR_N:
            pan = pan.sample(HAIR_N, random_state=SEED)
        rest = dd.drop(dd.nlargest(kk, "rate_t").index)
        picks = []
        for (tr, cd), m in pan.groupby(["ctx3", "covdec"]).size().items():
            pool = rest[(rest.ctx3 == tr) & (rest.covdec == cd)]
            if len(pool):
                picks.append(pool.sample(min(m, len(pool)), random_state=SEED))
        bg = pd.concat(picks) if picks else rest.sample(len(pan), random_state=SEED)
        pc, pn = fold_share(windows(pan))
        bc, bn = fold_share(windows(bg))
        res[tag] = {"half": HAIR_HALF, "panel_n": pn, "bg_n": bn, "panel": pc, "matched_bg": bc,
                    "ratio": round(pc.get("hairpin", 0.0) / max(bc.get("hairpin", 1e-9), 1e-9), 3)}
        print(f"  {tag:13s} panel {pc.get('hairpin', 0):.4f} vs matched bg "
              f"{bc.get('hairpin', 0):.4f}  ratio {res[tag]['ratio']}x  (n={pn}/{bn})", flush=True)

    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f"kmer14_{name}.json"), "w"), indent=1)
    return res


def collect():
    rows = []
    for name in C:
        f = os.path.join(OUT, f"kmer14_{name}.json")
        if not os.path.exists(f):
            print(f"MISSING {name}", flush=True)
            continue
        rows.append(json.load(open(f)))
    json.dump(rows, open(os.path.join(OUT, "kmer14_summary.json"), "w"), indent=1)
    hdr = (f"{'construct':22s} {'acc':13s} {'sites':>10s} {'global%':>8s} {'tri':>5s} "
           f"{'tri@.1':>7s} {'pen@.1':>7s} {'hair':>6s} {'hairNH':>6s} {'het%':>6s}")
    print(hdr); print("-" * len(hdr))
    for r in rows:
        at = lambda a: next((x["enr"] for x in r["arms"][a]["rows"] if abs(x["K"] - 0.1) < 1e-9), None)
        print(f"{r['display']:22s} {r['accession']:13s} {r['sites']:10,d} {r['global_index']:8.4f} "
              f"{str(r['preferred_trinuc']):>5s} {at('trinuc'):7.2f} {at('pentanuc'):7.2f} "
              f"{r['hairpin']['ratio']:6.2f} {r['hairpin_nohet']['ratio']:6.2f} "
              f"{100*r['het_share_obs_panel']:6.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--construct")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--jobs", type=int, default=7)
    a = ap.parse_args()
    if a.collect:
        return collect()
    if a.construct:
        return one(a.construct) and None
    if not a.all:
        ap.error("pass --construct, --all or --collect")
    import time
    os.makedirs(OUT, exist_ok=True)
    pend = list(C)
    running = []
    while pend or running:
        while pend and len(running) < a.jobs:
            n = pend.pop(0)
            log = open(os.path.join(OUT, f"{n}.log"), "w")
            running.append((n, subprocess.Popen(
                [sys.executable, os.path.abspath(__file__), "--construct", n],
                stdout=log, stderr=subprocess.STDOUT), log))
            print(f"launched {n}", flush=True)
        done = [x for x in running if x[1].poll() is not None]
        for n, p, log in done:
            log.close()
            print(f"{n} exited {p.returncode}", flush=True)
        running = [x for x in running if x[1].poll() is None]
        if running and not done:
            import time
            time.sleep
    collect()


if __name__ == "__main__":
    main()
