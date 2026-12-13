#!/usr/bin/env python
"""Fig 4 (fig:recurrence) - recurrence and base specificity at one representative hotspot gene.

WHAT IT SHOWS. Six editor constructs, every one INDIVIDUALLY NAMED (no pooled arm: a pooled
parquet sums coverage and edited counts over several constructs, so its index describes a dataset
and not an editor, which is why PAIR_TABLE.md:187 forbids pooled arms anywhere). Three carry the
engineered E. coli TadA deaminase and come from three independent studies, two carry an ADAR
deaminase domain (REPAIR carries ADAR2dd-E488Q, RECODE an ADAR1 domain, so these two are NOT the
same enzyme as each other), and one carries rat APOBEC1. Panel A is the whole-gene editing
landscape in CDS coordinates, panel B a base-resolution zoom with the mRNA sequence.

GENE SELECTION RULE, stated before looking at any gene and reported in candidates.csv:
  1. a covered target base needs cov_t >= 20 AND cov_c >= 20 in the arm concerned;
  2. positions with rate_t >= 0.9 are dropped (homozygous germline A>G / C>T in the cell line);
  3. the editor-induced rate at a position is d = max(0, rate_t - rate_c);
  4. a gene is ELIGIBLE if gencode v44 annotates it protein_coding and it carries >= 100 covered
     target bases in EVERY one of the six arms (5,992 genes qualify);
  5. eligible genes are ranked by the MINIMUM across the three TadA arms of the gene editor-induced
     editing index, sum(d * cov_t) / sum(cov_t);
  6. the figure gene is rank 1.
The ranking quantity is per-arm activity only. It never refers to WHICH positions two arms share,
which is the quantity the figure then measures, so the rule cannot manufacture the agreement the
figure reports. Rank 1 is TMEM11 and ranks 2-5 are MCAT, CCNB1IP1, PDXK and PGAM5; all five give
the same qualitative picture and TMEM11 is the most conservative of them on the triple-overlap
enrichment, so the illustration is not an outlier. (Without the protein_coding restriction the top
gene is the processed pseudogene RPSAP58, whose apparent CDS collects multi-mapped reads.)

ZOOM WINDOW RULE: the WIN-nt CDS window containing the most TadA-shared positions, most 5' on a tie.

Everything is read from manuscript/figures/data/fig4_recurrence/, written by
scripts/data/extract_fig4.py, so the figure rebuilds from the extracted values.
"""
from __future__ import annotations
import json
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, ConnectionPatch

from figstyle import set_style, save, DATADIR, FIGDIR, C_TADA, C_APOBEC, C_ADAR, CB

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(DATADIR, "fig4_recurrence")
GREY = CB["grey"]

THR = 0.01      # editor-induced rate above which a position counts as edited
DMAX = 0.70     # top of the shared square-root rate axis
WIN = 81        # zoom width, in CDS nucleotides
CMP = {"A": "T", "T": "A", "C": "G", "G": "C", "N": "N"}

# (arm key in tracks.csv.gz, display name, deaminase label, family colour, target base)
TRACKS = [
    ("ABEmax_565401", "ABEmax\nPRJNA565401",  "TadA",      C_TADA,   "A"),
    ("ABEmax_660112", "ABEmax\nPRJNA660112",  "TadA",      C_TADA,   "A"),
    ("ABE8e_811343",  "ABE8e\nPRJNA811343",   "TadA",      C_TADA,   "A"),
    ("REPAIR",        "REPAIRv1\nADAR2DD, PRJNA414340",  "ADAR2", C_ADAR, "A"),
    ("RECODE",        "MCP-ADAR1dd\nADAR1DD, PRJNA1393754", "ADAR1", C_ADAR, "A"),
    ("BE3_498063",    "BE3\nPRJNA498063",     "rAPOBEC1",  C_APOBEC, "C"),
]
# left-edge family brackets: (label, colour, first track index, last track index)
FAMILIES = [("TadA  A$\\rightarrow$G", C_TADA, 0, 2), ("ADAR  A$\\rightarrow$G", C_ADAR, 3, 4),
            ("APOBEC1\nC$\\rightarrow$U", C_APOBEC, 5, 5)]


def sqrt_scale(ax, label=False):
    ax.set_yscale("function", functions=(lambda v: np.sqrt(np.clip(v, 0, None)),
                                         lambda v: np.clip(v, 0, None) ** 2))
    ax.set_ylim(0, DMAX)
    ax.set_yticks([0.01, 0.10, 0.50])
    ax.set_yticklabels(["1", "10", "50"], fontsize=4.3, color="#777")
    ax.tick_params(axis="y", length=1.4, pad=0.8, colors="#aaa")
    # one dotted reference line at 10% so every lane can be read without its own labels
    ax.axhline(0.10, color="#c8cfd5", lw=0.35, ls=(0, (1.2, 1.8)), zorder=0)


def load():
    meta = json.load(open(os.path.join(DATA, "meta.json")))
    gene = meta["candidates"][0]
    gm = meta["genes"][gene]
    trk = pd.read_csv(os.path.join(DATA, "tracks.csv.gz"))
    trk = trk[trk.gene_sel == gene].copy()
    exons = pd.read_csv(os.path.join(DATA, f"cds_{gene}.csv")).sort_values("start")
    seq = open(os.path.join(DATA, f"seq_{gene}.txt")).read().strip()
    ov = json.load(open(os.path.join(DATA, "site_overlap.json")))
    return meta, gene, gm, trk, exons, seq, ov


def cds_map(exons, strand):
    """genomic position -> 0-based index along the concatenated CDS, 5' to 3'."""
    g = np.concatenate([np.arange(int(r.start), int(r.end) + 1) for _, r in exons.iterrows()])
    g = np.sort(g)[::-1] if strand == "-" else np.sort(g)
    return {int(p): i for i, p in enumerate(g)}, len(g)


def main():
    set_style()
    meta, gene, gm, trk, exons, seq, ov = load()
    strand, chrom, seq0 = gm["strand"], gm["chrom"], gm["seq_start"]
    cmap_, L = cds_map(exons, strand)

    def plus(p):
        i = p - seq0
        return seq[i] if 0 <= i < len(seq) else "N"

    def sense(p):
        return plus(p) if strand == "+" else CMP[plus(p)]

    def five_prime(p):
        """base immediately 5' of p in the mRNA."""
        return sense(p - 1) if strand == "+" else sense(p + 1)

    # ---- per-track data, restricted to the chosen CDS isoform ----------------------
    D, ED = {}, {}
    dropped = 0
    for key, *_ in TRACKS:
        x = trk[trk.track == key].copy()
        keep = x.pos.isin(cmap_)
        dropped += int((~keep).sum())
        x = x[keep]
        x["cds"] = x.pos.map(cmap_)
        D[key] = x.sort_values("cds")
        ED[key] = set(x.pos[x.d > THR])
    tada = meta["tada_arms"]
    shared = set.intersection(*[ED[k] for k in tada])
    cocov = set.intersection(*[set(D[k].pos) for k in tada])
    p_each = [len(ED[k]) / len(D[k]) for k in tada]
    exp_tri = len(cocov) * float(np.prod(p_each))
    print(f"[{gene}] {chrom} {strand}  CDS {L} nt in {len(exons)} exons; "
          f"{dropped} positions outside the chosen CDS isoform dropped")
    for key, name, deam, _, base in TRACKS:
        x = D[key]
        print(f"  {key:16s} {deam:9s} {len(x):4d} covered {base}  {len(ED[key]):4d} edited>{THR:.0%}  "
              f"index {(x.d * x.cov_t).sum() / x.cov_t.sum() * 100:.3f}%")
    anyT = set.union(*[ED[k] for k in tada])
    print(f"  TadA-shared positions {len(shared)} of {len(anyT)} "
          f"edited by any TadA arm; independence expectation {exp_tri:.1f} "
          f"({len(shared) / exp_tri:.1f}x)")
    # do the ADAR editors prefer the recurrently TadA-edited adenines? expectation is the
    # share of this gene's covered adenines that are TadA-shared.
    adar = [k for k, _, deam, _, b in TRACKS if deam.startswith("ADAR")]
    ad_hit = len(set.union(*[ED[k] for k in adar]) & shared)
    ad_n = len(set.union(*[ED[k] for k in adar]))
    frac_shared = len(shared) / len(D[tada[0]])
    ad_exp = ad_n * frac_shared
    print(f"  ADAR editors edit {ad_n} adenines here, {ad_hit} of them TadA-shared "
          f"(chance {ad_exp:.1f})")
    # 5'-U context, gene-wide
    def _fiveU(ps):
        return sum(1 for p in ps if (sense(p - 1) if strand == "+" else sense(p + 1)) == "T")
    allA = list(D[tada[0]].pos)
    nU_sh, nU_all = _fiveU(shared), _fiveU(allA)
    from scipy.stats import fisher_exact
    orr, pU = fisher_exact([[nU_sh, len(shared) - nU_sh],
                            [nU_all - nU_sh, (len(allA) - len(shared)) - (nU_all - nU_sh)]],
                           alternative="greater")
    _m, _e = f"{pU:.0e}".split("e")
    ptxt = f"{_m} \\times 10^{{{int(_e)}}}"
    print(f"  5'-U context: {nU_sh}/{len(shared)} of the TadA-shared adenines vs "
          f"{nU_all - nU_sh}/{len(allA) - len(shared)} of the rest "
          f"(Fisher one-sided OR {orr:.1f}, p {pU:.2g})")

    # ---- zoom window: most TadA-shared positions in WIN consecutive CDS nt ----------
    sh_cds = np.array(sorted(cmap_[p] for p in shared))
    best, bestn = 0, -1
    for s in range(0, max(L - WIN + 1, 1)):
        n = int(((sh_cds >= s) & (sh_cds < s + WIN)).sum())
        if n > bestn:
            best, bestn = s, n
    z0, z1 = best, best + WIN - 1
    print(f"  zoom CDS [{z0},{z1}] carries {bestn} of the {len(shared)} TadA-shared positions")

    # ---- figure ---------------------------------------------------------------------
    nT = len(TRACKS)
    fig = plt.figure(figsize=(6.5, 6.2))
    LEFT = 0.268
    gsA = fig.add_gridspec(nT + 1, 1, left=LEFT, right=0.985, top=0.962, bottom=0.555,
                           hspace=0.14, height_ratios=[0.40] + [1.0] * nT)
    gsB = fig.add_gridspec(nT + 1, 1, left=LEFT, right=0.985, top=0.490, bottom=0.075,
                           hspace=0.14, height_ratios=[0.66] + [1.0] * nT)

    axI = fig.add_subplot(gsA[0])          # exon ideogram
    axS = fig.add_subplot(gsB[0])          # mRNA sequence strip
    axA = [fig.add_subplot(gsA[i + 1]) for i in range(nT)]
    axB = [fig.add_subplot(gsB[i + 1]) for i in range(nT)]

    # exon ideogram over the whole CDS
    axI.set_xlim(-0.5, L - 0.5); axI.set_ylim(0, 1); axI.axis("off")
    bounds, run = [], 0
    for _, r in (exons.iloc[::-1] if strand == "-" else exons).iterrows():
        n = int(r.end) - int(r.start) + 1
        bounds.append((run, n)); run += n
    for i, (s, n) in enumerate(bounds):
        axI.add_patch(Rectangle((s - 0.5, 0.22), n, 0.46,
                                fc=("#cdd8e0" if i % 2 == 0 else "#edf2f6"),
                                ec="#8fa2b0", lw=0.45))
        if n > L * 0.08:
            axI.text(s + n / 2, 0.45, f"CDS exon {i + 1}", ha="center", va="center",
                     fontsize=4.6, color="#44525c")
    shared_cds = sorted(cmap_[p] for p in shared)
    for row, (key, name, deam, col, base) in enumerate(TRACKS):
        for ax, (lo, hi) in ((axA[row], (-0.5, L - 0.5)), (axB[row], (z0 - 0.6, z1 + 0.6))):
            ax.set_xlim(lo, hi); sqrt_scale(ax)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("bottom", "left"):
                ax.spines[s].set_linewidth(0.35); ax.spines[s].set_color("#aab2b8")
            # guide lines at the TadA-shared positions, behind everything
            inr = [c for c in shared_cds if lo <= c <= hi]
            ax.vlines(inr, 0, DMAX, color=GREY, lw=0.45, alpha=0.30, zorder=0)
            x = D[key]
            m = (x.cds >= lo) & (x.cds <= hi) & (x.d > 0)
            xs, ys = x.cds[m].values, np.clip(x.d[m].values, 0, DMAX)
            ax.vlines(xs, 0, ys, color=col, lw=(0.8 if ax is axA[row] else 1.6), zorder=3)
            # mark the recurrently edited bases: filled dot on the TadA arms
            if key in tada:
                mm = m & x.pos.isin(shared).values
                ax.plot(x.cds[mm].values, np.clip(x.d[mm].values, 0, DMAX), "o",
                        ms=(1.9 if ax is axA[row] else 3.2), mfc=col, mec="white",
                        mew=(0.25 if ax is axA[row] else 0.45), zorder=4, clip_on=False)
            else:  # open ring where a non-TadA editor hits a TadA-shared base
                mm = m & x.pos.isin(shared).values
                ax.plot(x.cds[mm].values, np.clip(x.d[mm].values, 0, DMAX), "o",
                        ms=(2.4 if ax is axA[row] else 4.0), mfc="white", mec=col,
                        mew=0.6, zorder=4, clip_on=False)
            ax.set_xticks([])
        for ax in (axA[row], axB[row]):
            head, sub = name.split("\n")
            ax.text(-0.034, 0.72, head, transform=ax.transAxes, ha="right", va="center",
                    fontsize=6.0, color=col, fontweight="bold")
            ax.text(-0.034, 0.26, sub, transform=ax.transAxes, ha="right", va="center",
                    fontsize=4.9, color="#6a7279")

    # zoom box in panel A and the connectors down to panel B
    for i, ax in enumerate(axA):
        ax.add_patch(Rectangle((z0 - 0.5, 0), WIN, DMAX, fc="#F7E7A6", ec="none",
                               alpha=0.45, zorder=1))
        for xe in (z0 - 0.5, z0 + WIN - 0.5):
            ax.plot([xe, xe], [0, DMAX], color="#9c8020", lw=0.55, zorder=6)
    axA[0].plot([z0 - 0.5, z0 + WIN - 0.5], [DMAX, DMAX], color="#9c8020", lw=0.55,
                zorder=6, clip_on=False)
    axA[-1].plot([z0 - 0.5, z0 + WIN - 0.5], [0, 0], color="#9c8020", lw=0.55, zorder=6)
    for xa, xb in ((z0 - 0.5, z0 - 0.6), (z0 + WIN - 0.5, z1 + 0.6)):
        fig.add_artist(ConnectionPatch(xyA=(xa, 0), coordsA=axA[-1].transData,
                                       xyB=(xb, 1.0), coordsB=axS.transData,
                                       color="#9c8020", lw=0.6, ls=(0, (2.5, 2)), alpha=0.8,
                                       zorder=0))

    # mRNA sequence strip over the zoom
    inv = {v: k for k, v in cmap_.items()}
    axS.set_xlim(z0 - 0.6, z1 + 0.6); axS.set_ylim(0, 1); axS.axis("off")
    nU = 0
    for c in range(z0, z1 + 1):
        p = inv[c]
        b = sense(p).replace("T", "U")
        isA = (b == "A")
        hot = p in shared
        axS.text(c, 0.30, b, ha="center", va="center", fontsize=4.9,
                 color=(C_TADA if hot else ("#444" if isA else "#b9c2c9")),
                 fontweight=("bold" if hot else "normal"), family="monospace")
        if hot:
            nU += (five_prime(p) == "T")
            axS.plot([c], [0.80], marker="v", ms=2.2, color=C_TADA, clip_on=False)
    axS.text(-0.020, 0.30, "mRNA", transform=axS.transAxes, ha="right", va="center",
             fontsize=6.0, color="#333", fontweight="bold")

    # x axes
    xt = list(range(0, L, 100)) + [L - 1]
    axA[-1].set_xticks(xt)
    axA[-1].set_xticklabels([str(t + 1) for t in xt])
    axA[-1].tick_params(axis="x", labelsize=5.4, length=2.0, pad=1.5)
    axA[-1].set_xlabel("position along the coding sequence (nt, 5$'$ to 3$'$)", fontsize=6.2,
                       labelpad=1.5)
    bt = [c for c in range(z0, z1 + 1) if (inv[c] % 20 == 0)]
    axB[-1].set_xticks(bt)
    axB[-1].set_xticklabels([f"{inv[c]:,}" for c in bt], fontsize=5.0)
    axB[-1].tick_params(axis="x", length=2.0, pad=1.5)
    axB[-1].set_xlabel(f"{chrom} coordinate (bp); CDS nt {z0 + 1}-{z1 + 1}", fontsize=6.2,
                       labelpad=1.5)

    for axs in (axA, axB):
        fig.text(0.097, (axs[0].get_position().y1 + axs[-1].get_position().y0) / 2,
                 "editor-induced editing rate (%, square-root scale)", rotation=90,
                 va="center", ha="center", fontsize=6.2)
    # family brackets down the left edge
    for lab, col, i0, i1 in FAMILIES:
        for axs in (axA, axB):
            y0 = axs[i1].get_position().y0; y1 = axs[i0].get_position().y1
            fig.lines.append(plt.Line2D([0.049, 0.049], [y0 + 0.004, y1 - 0.004],
                                        transform=fig.transFigure, color=col, lw=1.8))
            fig.text(0.039, (y0 + y1) / 2, lab, rotation=90, va="center", ha="center",
                     fontsize=(6.2 if "\n" not in lab else 5.0), fontweight="bold", color=col,
                     linespacing=1.0)

    fig.text(0.004, 0.995, "A", fontsize=10, fontweight="bold", va="top")
    fig.text(0.004, 0.512, "B", fontsize=10, fontweight="bold", va="top")

    # numbers the caption quotes, printed to the log rather than drawn on the figure
    tt = [v["fold"] for kk, v in ov.items() if v["deam_x"] == "TadA" and v["deam_y"] == "TadA"]
    ta = [v["fold"] for kk, v in ov.items()
          if {v["deam_x"], v["deam_y"]} & {"ADAR1", "ADAR2"} and "TadA" in (v["deam_x"], v["deam_y"])]
    print(f"  caption: {gene} {chrom} {strand} strand, {L} nt CDS in {len(exons)} exons")
    print(f"  caption: {len(shared)}/{len(anyT)} TadA-edited adenines shared by all three, "
          f"{len(shared) / exp_tri:.1f}x the independence expectation {exp_tri:.1f}; "
          f"ADAR editors hit {ad_hit} of them (chance {ad_exp:.1f})")
    print(f"  caption: 5'-U {nU_sh}/{len(shared)} vs {nU_all - nU_sh}/{len(allA) - len(shared)}, "
          f"P = {ptxt}; zoom holds {bestn} shared positions, {nU} in 5'-U")
    print(f"  caption: transcriptome-wide TadAxTadA {min(tt):.1f}-{max(tt):.1f}x, "
          f"TadAxADAR {min(ta):.2f}-{max(ta):.2f}x")
    save(fig, "fig_recurrence_hero.pdf")
    fig.savefig(os.path.join(FIGDIR, "fig_recurrence_hero.png"), dpi=200)


if __name__ == "__main__":
    main()
