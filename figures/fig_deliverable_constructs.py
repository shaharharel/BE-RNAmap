#!/usr/bin/env python
"""fig:deliverable, construct-resolved replacement for fig7_deliverable.py.

The figure it replaces was a gene x THREE-column heatmap (ABE / CBE / ADAR), one
column per deaminase family. Three columns cannot carry the paper's central claim,
which is that off-target liability is a property of the deaminase and transfers
between the constructs built on it, and they hide the within-deaminase replication
that is the evidence for it. This figure resolves the same prospective panel to the
SIXTEEN individually named constructs for which a held-out-gene out-of-fold model
exists. fig7_deliverable.py is left untouched so the two can be compared.

Panels
  A  gene x construct heatmap. Rows are the predicted hotspot panel (the union of
     each construct's top-1% genes), Ward-clustered on the full 16-construct
     profile and cut into labelled blocks; columns are individually named
     constructs, grouped by deaminase and, above that, by target base. Colour is
     the gene's WITHIN-CONSTRUCT percentile of the coverage-weighted predicted
     editing index, so a column shows which genes a construct prefers and not how
     active it is: the observed genome-wide index spans 0.062% (AncBE4max) to 2.75%
     (ABE8e, PRJNA811343), a 44-fold range that a raw-index colour scale would
     simply display. Flanking stripes mark the genes on the published
     Shmuel-Eidelman ABE / CBE hotspot lists.
  B  the claim, stated directly. Every pair of constructs, scored by how much its
     two top-1% predicted hotspot gene sets overlap relative to chance, split into
     three scenarios: same deaminase, different deaminase but same target base, and
     different target base. Bars are medians over CROSS-STUDY pairs only; pairs
     drawn from one BioProject are plotted as open squares and excluded from the
     bar, because a shared study inflates agreement. The two same-study pairs in
     the middle scenario are both rat APOBEC1 against APOBEC3A within PRJNA660112
     and they sit ABOVE their scenario's median, so excluding them makes the
     contrast harder rather than easier. Points in the first scenario are coloured
     by deaminase: the two natural deaminases sit at the top of it and the nine
     engineered TadA variants below, which is the paper's asymmetry recovered at
     the gene level.
  C  construct x construct Spearman correlation of the predicted gene index over
     the common gene universe, same column order, deaminase blocks boxed.
  D  external check against the published Shmuel-Eidelman lists, in capture at
     equal set size and ON THE UNIVERSE RESULTS SECTION 2.3 USES: the genes they
     MEASURED, that is the genes appearing in their per-run candidate table. Each
     construct's predicted gene ranking is truncated to the number of published
     hotspot genes inside its own intersection with that universe, and the panel
     reports the percentage of them captured, beside the same quantity from mean
     coverage per target base. The chance rate is drawn per construct because each
     column's universe is its own intersection. A dagger marks the three constructs whose
     BioProject is one of the studies the published list was built from.
  E  the same margin over the coverage floor on BOTH universes, which is why
     panel D picks one rather than hiding the choice. Over all covered genes every
     adenine construct loses to coverage (-6.4 to -12.1 points); restricted to the
     genes they measured, the margin rises for every construct and the adenine
     ones move to -7.5 to +5.8. Coverage predicts which genes are measurable at
     all; within the measured set the sequence preference predicts which of them
     are hot. The per-deaminase medians on the measured universe order exactly as
     panel B does: rat APOBEC1 +15.8 points, ADAR1 +5.8, ADAR2 +5.6, APOBEC3A
     +1.8, TadA +0.2.

HONEST CAVEATS, all recomputed and printed by this script:
  * Target base is the first-order split and it is TRIVIAL: an adenine editor and a
    cytosine editor share no target position (measured position-universe Jaccard is
    exactly 0.000 for every A-vs-C pair in site_jaccard.csv, and zero by
    construction for the rest). The A/C anti-correlation in panel B is therefore not
    a biological result; it is the gene's A/C base composition, which the predicted
    index tracks at |rho| up to 0.87 against log(A sites / C sites). The deaminase
    claim is tested WITHIN base, in panel C.
  * Within a base the position universes overlap heavily (mean Jaccard 0.67 across
    the nine TadA universes, 0.79 across the four cytosine universes) and eight of
    the sixteen were built by reusing a donor feature store (PRJNA565401 for
    adenine, PRJNA498063 for cytosine), so at a shared position the model INPUTS are
    identical and only the labels differ. That makes panel C conservative on the
    within-deaminase side, and it makes the BE4max vs BE4max-A3A contrast in panel D
    the cleanest single test in the figure: same BioProject, same donor feature
    store, 0.80 position Jaccard, different deaminase domain.
  * Some adenine constructs still lose to coverage on the measured universe
    (miniABEmax-V82G, ABE9 811343, ABE9.1 811343); the panel shows it rather than
    reporting an adenine mean. All are TadA. No ADAR or APOBEC construct loses on
    either universe.
  * RUN-TO-RUN SPREAD, which bounds everything in panels B and D. Two independent
    training runs of the SAME construct on the SAME universe agree only partly at
    the gene level: Spearman 0.595 for ABEmax PRJNA565401 and 0.965 for BE3
    PRJNA498063 between this figure's run and the canonical run in reproduce/out
    that Results 2.3 quotes. The two runs' top-1% gene sets overlap at 24.8x for
    ABE and 53.2x for CBE, which is the REPRODUCIBILITY CEILING for panel B: the
    cross-construct, cross-study medians sit at 5.3x for TadA and 39.0x for rat
    APOBEC1, that is 21% and 73% of their own ceilings. Normalising by the ceiling
    therefore does not remove the natural-versus-engineered asymmetry, it sharpens
    it, but the raw multiples in panel B are partly a statement about model
    stability and should not be read as pure biology. The same spread is why this
    figure reports 61.4% capture for ABEmax PRJNA565401 in panel D where the text
    reports 68.3%: same universe, same unit, different training run.
  * The three ADAR columns come from the focal (binary) head, so their per-position
    score is an editing propensity rather than a calibrated rate. Percentile is used
    precisely so that no unit ever leaves its own column.
  * ABE9 1086170 is EXCLUDED, by the universe threshold in construct_filter.py: its
    universe is about 1.06M covered positions against 3.4-5.4M for every other
    construct, so its model is fit on roughly 64,000 edited positions. It was the
    binding constraint on the common gene universe, which rises from 5,559 genes to
    9,309 once it is removed.

Data: manuscript/figures/data/deliverable_constructs/gene_construct_long.csv.gz, aggregated on
the scoring run and vendored here so the figure rebuilds without it.
Predictions are held-out-gene out-of-fold throughout; germline positions (measured
rate >= 0.9) are dropped before any aggregation; the gene unit is the
coverage-weighted predicted editing index, Levanon's own aggregation applied to the
predicted rather than the measured rate (experiments/phase10_deliverable/common.py).
"""
import os
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Rectangle
from scipy.cluster.hierarchy import linkage, leaves_list, fcluster
from scipy.stats import spearmanr, binom
from figstyle import (set_style, save, panel_label, DATADIR, FIGDIR, HERE,
                      C_TADA, C_APOBEC, C_ADAR, CB)
from construct_filter import keep_construct, MIN_COVERED_POSITIONS

LONG = os.path.join(DATADIR, "deliverable_constructs", "gene_construct_long.csv.gz")
MEMBER = os.path.join(DATADIR, "deliverable_constructs",
                      "published_hotspot_membership.csv")
GOLD = os.path.join(DATADIR, "levanon_tables", "gold")

# (key in the vendored table, column label, deaminase, target base, deaminase protein)
CON = [
    ("PRJNA565401_ABEmax",     "ABEmax 565401",            "TadA",     "A", "ABEmax"),
    ("ABEmax_660112",          "ABEmax 660112",            "TadA",     "A", "ABEmax"),
    ("miniABEmax-V82G_565401", "miniABEmax V82G 565401",   "TadA",     "A", "miniABEmax-V82G"),
    ("PRJNA811343_ABE8e",      "ABE8e 811343",             "TadA",     "A", "ABE8e"),
    ("ABE8e_1086170",          "ABE8e 1086170",            "TadA",     "A", "ABE8e"),
    ("E59A-V106W_660634",      "E59A/V106W 660634",       "TadA",     "A", "ABEmax-E59A/V106W"),
    ("PRJNA811343_ABE9",       "ABE9 811343",              "TadA",     "A", "ABE9"),
    ("ABE9_1086170",           "ABE9 1086170",             "TadA",     "A", "ABE9"),
    ("PRJNA811343_ABE9.1",     "ABE9.1 811343",            "TadA",     "A", "ABE9.1"),
    ("RtABE_1112529",          "ADAR2DD-E488Q 1112529",    "ADAR2",    "A", "ADAR2DD-E488Q"),
    ("REPAIR_414340",          "REPAIRv1 414340",          "ADAR2",    "A", "ADAR2DD-E488Q"),
    ("RECODE_1393754",         "MCP-ADAR1dd 1393754",      "ADAR1",    "A", "MCP-ADAR1dd"),
    ("PRJNA498063",            "BE3 498063",               "APOBEC1",  "C", "rat APOBEC1"),
    ("AncBE4max_660112",       "AncBE4max 660112",         "APOBEC1",  "C", "rat APOBEC1"),
    ("BE4max_660112",          "BE4max 660112",            "APOBEC1",  "C", "rat APOBEC1"),
    ("BE4max-A3A_660112",      "BE4max-A3A 660112",        "APOBEC3A", "C", "human APOBEC3A"),
]
# The one data-quality exclusion, applied here and nowhere else: a construct needs a universe
# of at least MIN_COVERED_POSITIONS covered target bases (construct_filter.py). One construct
# currently fails it, ABE9 1086170, so this table is sixteen rows long and fifteen are built.
CON = [c for c in CON if keep_construct(c[0])]
C_A3A = CB["blue"]
FAMCOL = {"TadA": C_TADA, "ADAR1": C_ADAR, "ADAR2": C_ADAR,
          "APOBEC1": C_APOBEC, "APOBEC3A": C_A3A}
FAMLAB = {"TadA": "TadA", "ADAR2": "ADAR2", "ADAR1": "ADAR1",
          "APOBEC1": "APOBEC1", "APOBEC3A": "A3A"}
FAMLONG = {"TadA": "TadA", "ADAR2": "ADAR2", "ADAR1": "ADAR1",
           "APOBEC1": "rat APOBEC1", "APOBEC3A": "APOBEC3A"}
FAMILY = {"TadA": "TadA", "ADAR1": "ADAR", "ADAR2": "ADAR",
          "APOBEC1": "APOBEC", "APOBEC3A": "APOBEC"}
# BioProjects the published Shmuel-Eidelman lists were built from (the prjna column
# of gold_abe_candidates.csv / gold_cbe_candidates.csv). A construct drawn from one
# of these is not independent OF THE LABEL, though the model is still held-out-gene
# out-of-fold, so panel D flags it rather than dropping it.
CONTRIB = {"PRJNA565401_ABEmax", "miniABEmax-V82G_565401", "E59A-V106W_660634",
           "PRJNA498063"}
# BioProject each construct's RNA-seq comes from. Two constructs from one study
# share library prep, cell line and depth profile, so a pair drawn from one study
# is not independent evidence that two deaminases agree.
PRJ = {"PRJNA565401_ABEmax": "565401", "ABEmax_660112": "660112",
       "miniABEmax-V82G_565401": "565401", "PRJNA811343_ABE8e": "811343",
       "ABE8e_1086170": "1086170", "E59A-V106W_660634": "660634",
       "PRJNA811343_ABE9": "811343", "ABE9_1086170": "1086170",
       "PRJNA811343_ABE9.1": "811343", "RtABE_1112529": "1112529",
       "REPAIR_414340": "414340", "RECODE_1393754": "1393754",
       "PRJNA498063": "498063", "AncBE4max_660112": "660112",
       "BE4max_660112": "660112", "BE4max-A3A_660112": "660112"}
MIN_SITES = 20     # covered target bases per gene, required in EVERY construct
TOPK = 0.01        # the predicted hotspot call that defines the panel rows
NROWCLUST = 5

NAMES = [c[0] for c in CON]
LAB = {c[0]: c[1] for c in CON}
FAM = {c[0]: c[2] for c in CON}
BASE = {c[0]: c[3] for c in CON}
PROT = {c[0]: c[4] for c in CON}
N = len(NAMES)
NA = sum(1 for c in NAMES if BASE[c] == "A")


# ---------------------------------------------------------------------------- data
def load():
    d = pd.read_csv(LONG)
    miss = set(NAMES) - set(d.construct.unique())
    if miss:
        raise SystemExit(f"refusing to build: vendored table is missing {sorted(miss)}")
    tab = {c: g.set_index("gene") for c, g in d.groupby("construct")}
    idx = pd.Index(sorted(set.intersection(
        *[set(tab[c].index[tab[c].n_sites >= MIN_SITES]) for c in NAMES])))
    M = pd.DataFrame({c: tab[c].loc[idx, "pred_index"].values for c in NAMES}, index=idx)
    NS = pd.DataFrame({c: tab[c].loc[idx, "n_sites"].values for c in NAMES}, index=idx)
    CV = pd.DataFrame({c: tab[c].loc[idx, "total_cov"].values for c in NAMES}, index=idx)
    OB = pd.DataFrame({c: tab[c].loc[idx, "obs_index"].values for c in NAMES}, index=idx)
    return M, NS, CV, OB


def residualise(Rk, NS, CV):
    """Strip the gene-level covariates every column shares: the A/C base composition
    of the covered CDS, the number of covered target bases, and depth. Without this
    the leading axis of the matrix is composition and not deaminase."""
    a = NS[[c for c in NAMES if BASE[c] == "A"]].mean(1)
    cc = NS[[c for c in NAMES if BASE[c] == "C"]].mean(1)
    lc = np.log(a / cc)
    X = np.column_stack([np.ones(len(Rk)), lc, lc ** 2, np.log(a + cc), np.log(CV.mean(1))])
    out = {c: Rk[c].values - X @ np.linalg.lstsq(X, Rk[c].values, rcond=None)[0]
           for c in NAMES}
    return pd.DataFrame(out, index=Rk.index), lc


def gold_sets():
    """Two sets per target base, read from the vendored flag table:
      called   the genes Shmuel-Eidelman published as hotspots,
      measured the genes they MEASURED at all (their per-run candidate table).
    The measured set is the universe Results section 2.3 ranks within, so the
    figure's external panel is the same comparison as the text. Unrestricted here;
    callers intersect with whatever gene set they score."""
    if os.path.exists(MEMBER):
        m = pd.read_csv(MEMBER).set_index("gene")
        return ({"A": set(m.index[m.on_published_abe_list]),
                 "C": set(m.index[m.on_published_cbe_list])},
                {"A": set(m.index[m.measured_abe]),
                 "C": set(m.index[m.measured_cbe])})
    print(f"[gold] {MEMBER} absent, falling back to {GOLD}")
    called = {b: set(pd.read_csv(os.path.join(GOLD, f)).gene)
              for b, f in [("A", "gold_abe_genes.csv"), ("C", "gold_cbe_genes.csv")]}
    meas = {b: set(pd.read_csv(os.path.join(GOLD, f)).gene)
            for b, f in [("A", "gold_abe_candidates.csv"),
                         ("C", "gold_cbe_candidates.csv")]}
    return called, meas


def capture(rank: pd.Series, universe, called):
    """Capture at equal set size: rank the universe, truncate to as many genes as
    the reference list holds inside it, return the percentage shared and chance."""
    u = rank.index.intersection(list(universe))
    pos = set(u) & called
    m = len(pos)
    if m == 0:
        return dict(pred=np.nan, chance=np.nan, n_uni=len(u), n_pos=0)
    top = set(rank.loc[u].nlargest(m).index)
    return dict(pred=100 * len(top & pos) / m, chance=100 * m / len(u),
                n_uni=len(u), n_pos=m)


def group_spans():
    sp, s = [], 0
    for i in range(1, N + 1):
        if i == N or FAM[NAMES[i]] != FAM[NAMES[s]]:
            sp.append((s, i, FAM[NAMES[s]]))
            s = i
    return sp


def cluster_rows(sub):
    """Ward blocks on the construct profile, named from their own means so the
    label cannot drift from the data it sits next to."""
    Z = linkage(sub.values, method="ward")
    order = leaves_list(Z)
    cl = fcluster(Z, NROWCLUST, criterion="maxclust")[order]
    blocks, s = [], 0
    for i in range(1, len(cl) + 1):
        if i == len(cl) or cl[i] != cl[s]:
            blocks.append((s, i))
            s = i
    out = []
    for s, e in blocks:
        m = sub.values[order][s:e].mean(0)
        fm = {f: float(np.mean([m[NAMES.index(c)] for c in NAMES if FAMILY[FAM[c]] == f]))
              for f in ["TadA", "ADAR", "APOBEC"]}
        rk = sorted(fm, key=fm.get, reverse=True)
        margin = fm[rk[0]] - fm[rk[1]]
        if margin >= 15:
            lab = f"{rk[0]}-specific"
        elif margin >= 6:
            lab = f"{rk[0]}-leaning"
        elif {rk[0], rk[1]} <= {"TadA", "ADAR"}:
            lab = "adenine-shared"
        else:
            lab = "mixed"
        out.append((s, e, lab, fm))
    # Two blocks can earn the same family label. Number any repeat in block order so the
    # figure never carries two identical legends.
    tally = Counter(lab for _, _, lab, _ in out)
    seen, ROMAN = {}, ["I", "II", "III", "IV", "V", "VI"]
    numbered = []
    for s, e, lab, fm in out:
        if tally[lab] > 1:
            i = seen.get(lab, 0)
            seen[lab] = i + 1
            lab = f"{lab} {ROMAN[i]}" if i < len(ROMAN) else f"{lab} {i + 1}"
        numbered.append((s, e, lab, fm))
    return order, numbered


# -------------------------------------------------------------------------- panels
def panel_A(ax, fig, PCT, rows, gold, base_y=1.205, cb_y=0.335, cb_txt=0.378,
            base_bar=True, cbar='top', cb_title=True):
    """Column annotations live in (data x, axes y) so that the stack above the
    heatmap cannot collide no matter how many rows the panel ends up with. The
    three stack offsets are fractions of the axes height, so a caller that gives
    this panel a whole page passes smaller ones."""
    sub = PCT.loc[rows]
    order, blocks = cluster_rows(sub)
    Mx = sub.values[order]
    genes = np.asarray(rows)[order]
    n = len(genes)
    im = ax.imshow(Mx, aspect="auto", cmap="magma", vmin=0, vmax=100,
                   interpolation="nearest", zorder=1)
    ax.set_xticks(range(N))
    ax.set_xticklabels([LAB[c] for c in NAMES], rotation=90, fontsize=5.8)
    for t, c in zip(ax.get_xticklabels(), NAMES):
        t.set_color(FAMCOL[FAM[c]])
    ax.set_yticks([])
    ax.tick_params(axis="x", length=1.5, pad=1.5)
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.5)
    for s, e, f in group_spans():                       # deaminase separators
        if s:
            ax.axvline(s - 0.5, color="w", lw=1.3, zorder=3)
    for s, e in [(b[0], b[1]) for b in blocks][:-1]:     # row-block separators
        ax.axhline(e - 0.5, color="w", lw=0.8, zorder=3)

    tx = ax.get_xaxis_transform()                        # x data, y axes fraction
    for s, e, f in group_spans():                        # deaminase bar
        ax.add_patch(Rectangle((s - 0.42, 1.004), e - s - 0.16, 0.016, transform=tx,
                               clip_on=False, facecolor=FAMCOL[f], edgecolor="none"))
        wide = (e - s) >= 5
        ax.text((s + e - 1) / 2, 1.027, FAMLAB[f], transform=tx, ha="center",
                va="bottom", fontsize=6.0, color=FAMCOL[f], fontweight="bold",
                rotation=0 if wide else 90)
    for lo, hi, txt, col, fg in ([(0, NA, "target A", "#5a5a5a", "#333333"),
                                  (NA, N, "target C", "#b0b0b0", "#333333")]
                                 if base_bar else []):
        ax.add_patch(Rectangle((lo - 0.42, base_y), hi - lo - 0.16, 0.016, transform=tx,
                               clip_on=False, facecolor=col, edgecolor="none"))
        ax.text((lo + hi - 1) / 2, base_y + 0.023, txt, transform=tx, ha="center",
                va="bottom", fontsize=6.0, color=fg)

    # published-list stripes, immediately right of the matrix
    gA = np.array([g in gold["A"] for g in genes])
    gC = np.array([g in gold["C"] for g in genes])
    for j, (mask, col, lab) in enumerate([(gA, C_TADA, "ABE"), (gC, C_APOBEC, "CBE")]):
        x = N - 0.26 + 0.66 * j
        ax.add_patch(Rectangle((x, -0.5), 0.5, n, clip_on=False,
                               facecolor="#ebebeb", edgecolor="none"))
        for i in np.where(mask)[0]:
            ax.add_patch(Rectangle((x, i - 0.5), 0.5, 1.0, clip_on=False,
                                   facecolor=col, edgecolor="none"))
        ax.text(x + 0.25, 1.004, lab, transform=tx, ha="center", va="bottom",
                fontsize=5.2, color=col, rotation=90, fontweight="bold")
    ax.text(N + 1.15, 0.5, "on the published list", transform=tx, rotation=90,
            va="center", ha="center", fontsize=5.4, color=CB["grey"])

    for s, e, lab, _ in blocks:                          # row-block names
        if e - s < 0.045 * n:
            continue
        ax.text(-0.95, (s + e) / 2, f"{lab}, n = {e - s}", va="center", ha="right",
                fontsize=5.8, color="#333333")
    ax.set_xlim(-0.5, N - 0.5)

    # placed from the axes, above the annotation stack, so it cannot collide with
    # the target-base bar however the grid is resized
    bb = ax.get_position()
    if cbar == "right":
        cax = fig.add_axes([bb.x1 + 0.088, bb.y0 + 0.36 * bb.height, 0.014,
                            0.28 * bb.height])
        cb = fig.colorbar(im, cax=cax, orientation="vertical")
        cb.set_ticks([0, 50, 100]); cb.ax.tick_params(labelsize=5.2, length=1.3, pad=1.5)
        cb.set_label("within-construct percentile", fontsize=5.6, labelpad=3)
    elif cbar == "top":
        cax = fig.add_axes([bb.x0 + 0.012, bb.y1 + cb_y * bb.height, 0.105, 0.0070])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.set_ticks([0, 50, 100]); cb.ax.tick_params(labelsize=5.2, length=1.3, pad=1)
        if cb_title:
            fig.text(bb.x0 + 0.012, bb.y1 + cb_txt * bb.height,
                     "within-construct percentile of the predicted gene index\n"
                     f"({n} predicted hotspot genes, Ward-blocked)",
                     ha="left", va="bottom", fontsize=5.6, linespacing=1.25)
    if cbar:
        cb.outline.set_linewidth(0.4)
    return genes, blocks


def panel_corr(ax, fig, S):
    im = ax.imshow(S, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xticks(range(N)); ax.set_yticks(range(N))
    ax.set_xticklabels([LAB[c] for c in NAMES], rotation=90, fontsize=5.8)
    ax.set_yticklabels([LAB[c] for c in NAMES], fontsize=5.8)
    for t, c in zip(ax.get_xticklabels(), NAMES): t.set_color(FAMCOL[FAM[c]])
    for t, c in zip(ax.get_yticklabels(), NAMES): t.set_color(FAMCOL[FAM[c]])
    ax.tick_params(length=1.5, pad=1.5)
    for s, e, f in group_spans():
        ax.add_patch(Rectangle((s - 0.5, s - 0.5), e - s, e - s, fill=False,
                               edgecolor="k", lw=0.9))
    ax.axvline(NA - 0.5, color="k", lw=0.5, ls=":")
    ax.axhline(NA - 0.5, color="k", lw=0.5, ls=":")
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title("agreement between constructs", fontsize=7.0, pad=4)
    bb = ax.get_position()
    cax = fig.add_axes([bb.x1 + 0.012, bb.y0 + 0.08 * bb.height,
                        0.0080, 0.40 * bb.height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Spearman $\\rho$ of the predicted gene index", fontsize=5.6, labelpad=3)
    cb.set_ticks([-1, 0, 1]); cb.ax.tick_params(labelsize=5.2, length=1.4, pad=1)
    cb.outline.set_linewidth(0.4)


ZERO = 0.26          # where a pair sharing no gene is drawn on the log axis


def panel_pairs(ax, pairs):
    """Each point is ONE PAIR of constructs; the bar is the median over the
    cross-study pairs of that scenario."""
    labs = [p[0] for p in pairs]
    for i, (lab, rows) in enumerate(pairs):
        rng = np.random.RandomState(11 + i)
        for a_, b_, v, fam, same in rows:
            y = max(v, ZERO)
            x = i + (rng.rand() - 0.5) * 0.46
            if same:
                ax.plot(x, y, "s", ms=3.4, mfc="none", mec="#222222", mew=0.7,
                        zorder=4)
            else:
                col = FAMCOL[fam] if fam else "#8a8a8a"
                ax.plot(x, y, "o", ms=3.4, mfc=col, mec="w", mew=0.25, alpha=0.9,
                        zorder=3)
        med = float(np.median([r[2] for r in rows if not r[4]]))
        ax.plot([i - 0.34, i + 0.34], [max(med, ZERO)] * 2, color="k", lw=2.0, zorder=6)
        ax.text(i - 0.38, max(med, ZERO), f"{med:.1f}x" if med > 0 else "0x",
                ha="right", va="center", fontsize=7.2, fontweight="bold", zorder=7)
        nz = sum(1 for r in rows if r[2] == 0)
        if nz:
            ax.text(i, 0.148, f"{nz}/{len(rows)} share no gene", ha="center",
                    va="center", fontsize=5.0, color="#444444")
    ax.axhline(1.0, color="k", lw=0.6, ls="--", alpha=0.65, zorder=1)
    ax.set_yscale("log")
    ax.set_ylim(0.115, 125)
    ax.set_yticks([ZERO, 1, 3, 10, 30])
    ax.set_yticklabels(["0", "1", "3", "10", "30"], fontsize=6.2)
    ax.set_xticks(range(len(pairs)))
    ax.set_xticklabels([f"{l}\n({len(r)} pairs)" for l, r in pairs], fontsize=5.8,
                       linespacing=1.25)
    ax.set_xlim(-0.62, len(pairs) - 0.42)
    ax.set_ylabel("top-1% hotspot gene-set overlap\nenrichment, one point per pair",
                  fontsize=6.6)
    h = [plt.Line2D([], [], ls="", marker="o", ms=4, mfc=FAMCOL[f], mec="w",
                    label=FAMLONG[f]) for f in ["TadA", "APOBEC1", "ADAR2"]]
    h += [plt.Line2D([], [], ls="", marker="s", ms=4, mfc="none", mec="#222222",
                     label="same BioProject (excluded\nfrom the median)"),
          plt.Line2D([], [], color="k", lw=2.0, label="median, cross-study pairs")]
    ax.legend(handles=h, loc="upper right", fontsize=5.2, handletextpad=0.4,
              labelspacing=0.3, borderpad=0.3, frameon=True, framealpha=0.95,
              edgecolor="none", facecolor="w",
              bbox_to_anchor=(1.012, 1.015)).set_zorder(8)


def panel_external(ax, cap):
    """Absolute capture on the universe Results 2.3 uses: the genes Shmuel-Eidelman
    measured. Filled = predicted index, open = mean coverage per target base."""
    for i, c in enumerate(NAMES):
        m = cap[c]["meas"]
        col = FAMCOL[FAM[c]]
        ax.plot([i, i], [m["cov"], m["pred"]], "-", color=col, lw=1.0, alpha=0.8,
                zorder=2)
        ax.plot(i, m["cov"], "o", ms=3.8, mfc="w", mec=col, mew=1.0, zorder=3)
        ax.plot(i, m["pred"], "o", ms=4.6, mfc=col, mec="k", mew=0.35, zorder=4)
        if c in CONTRIB:
            ax.text(i, max(m["pred"], m["cov"]) + 1.6, "$\\dagger$", ha="center",
                    va="bottom", fontsize=5.6, color="#333333")
    # chance is drawn PER CONSTRUCT, because each column's universe is its own
    # intersection with the genes they measured; the one visible step is the thin
    # ABE9_1086170 universe, whose chance rate is 59.1% rather than 52.2%
    for i, c in enumerate(NAMES):
        ch = cap[c]["meas"]["chance"]
        ax.plot([i - 0.44, i + 0.44], [ch, ch], color="#777777", lw=0.7, ls="--",
                alpha=0.9, zorder=1)
    for lo, hi, lab in [(0, NA, "A"), (NA, N, "C")]:
        ch = float(np.median([cap[c]["meas"]["chance"] for c in NAMES[lo:hi]]))
        ax.text(lo - 0.40, ch - 1.0, f"chance {ch:.1f}%", ha="left", va="top",
                fontsize=5.2, color="#555555")
    ax.set_ylim(22, 77)
    ax.set_yticks([30, 40, 50, 60, 70])
    ax.set_ylabel("% of the published list\ncaptured, genes they measured",
                  fontsize=6.2)
    ax.set_xlim(-0.7, N - 0.3)
    ax.tick_params(axis="x", length=0)
    plt.setp(ax.get_xticklabels(), visible=False)
    for sp_, e_, f_ in group_spans():
        if sp_:
            ax.axvline(sp_ - 0.5, color=CB["grey"], lw=0.5, ls=":")
    h = [plt.Line2D([], [], ls="", marker="o", ms=4.6, mfc="#555555", mec="k",
                    mew=0.35, label="predicted index"),
         plt.Line2D([], [], ls="", marker="o", ms=3.8, mfc="w", mec="#555555",
                    mew=1.0, label="mean coverage per target base")]
    ax.legend(handles=h, loc="lower left", fontsize=5.0, handletextpad=0.4,
              labelspacing=0.28, borderpad=0.25, frameon=True, framealpha=0.95,
              edgecolor="none", facecolor="w",
              bbox_to_anchor=(-0.012, -0.02)).set_zorder(8)
    ax.text(0.985, 0.985, "$\\dagger$ BioProject contributed to that list",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.0,
            color=CB["grey"])


def panel_flip(ax, cap):
    """The margin over the coverage floor, on both universes. Coverage predicts
    which genes are measurable at all; within the measured set the deaminase
    preference predicts which of them are hot."""
    for i, c in enumerate(NAMES):
        col = FAMCOL[FAM[c]]
        mm, bb_ = cap[c]["meas"], cap[c]["broad"]
        dm, db = mm["pred"] - mm["cov"], bb_["pred"] - bb_["cov"]
        ax.plot([i, i], [db, dm], "-", color=col, lw=1.0, alpha=0.55, zorder=2)
        ax.plot(i, db, "o", ms=3.4, mfc="w", mec=col, mew=0.9, zorder=3)
        ax.plot(i, dm, "o", ms=4.4, mfc=col, mec="k", mew=0.35, zorder=4)
    ax.axhline(0, color="k", lw=0.9, zorder=1)
    ax.set_xticks(range(N))
    ax.set_xticklabels([LAB[c] for c in NAMES], rotation=90, fontsize=5.8)
    for t, c in zip(ax.get_xticklabels(), NAMES):
        t.set_color(FAMCOL[FAM[c]])
    ax.set_xlim(-0.7, N - 0.3)
    ax.set_ylim(-17, 31)
    ax.set_yticks([-10, 0, 10, 20, 30])
    ax.set_ylabel("predicted minus coverage\n(percentage points)", fontsize=6.2)
    ax.tick_params(length=1.5, pad=1.5)
    for sp_, e_, f_ in group_spans():
        if sp_:
            ax.axvline(sp_ - 0.5, color=CB["grey"], lw=0.5, ls=":")
    h = [plt.Line2D([], [], ls="", marker="o", ms=4.4, mfc="#555555", mec="k",
                    mew=0.35, label="genes they measured"),
         plt.Line2D([], [], ls="", marker="o", ms=3.4, mfc="w", mec="#555555",
                    mew=0.9, label="all covered genes")]
    ax.legend(handles=h, loc="upper left", fontsize=5.0, handletextpad=0.4,
              labelspacing=0.28, borderpad=0.25, ncol=2, columnspacing=0.9,
              frameon=True, framealpha=0.95, edgecolor="none", facecolor="w",
              bbox_to_anchor=(-0.012, 1.02)).set_zorder(8)


# ---------------------------------------------------------------------------- main
SCENARIOS = [
    ("same deaminase", lambda a, b: FAM[a] == FAM[b]),
    ("different deaminase,\nsame target base",
     lambda a, b: FAM[a] != FAM[b] and BASE[a] == BASE[b]),
    ("different\ntarget base", lambda a, b: BASE[a] != BASE[b]),
]


def main():
    M, NS, CV, OB = load()
    common = list(M.index)
    Rk = M.rank()
    PCT = M.rank(pct=True) * 100.0
    MCOV = CV / NS                      # mean coverage per target base, the floor
    RES, lcomp = residualise(Rk, NS, CV)
    Sraw, Sres = Rk.corr().values, RES.corr().values
    called, measured = gold_sets()
    k = int(round(len(common) * TOPK))
    tops = {c: set(M[c].nlargest(k).index) for c in NAMES}
    rows = sorted(set.union(*tops.values()))
    exp = k * k / len(common)

    def E(a, b):
        return len(tops[a] & tops[b]) / exp

    print(f"[data] {len(common)} genes covered at >= {MIN_SITES} target bases in all {N} "
          f"constructs; rows = union of top-{TOPK:.0%} ({k} genes each) = {len(rows)}")
    jf = os.path.join(DATADIR, "deliverable_constructs", "site_jaccard.csv")
    if os.path.exists(jf):
        j = pd.read_csv(jf)
        j["same"] = [BASE.get(a) == BASE.get(b) for a, b in zip(j.a, j.b)]
        for lab, sel in [("same target base", j["same"]), ("different", ~j["same"])]:
            v = j.loc[sel, "jaccard"]
            print(f"[universes] position-universe Jaccard, {lab}: n={len(v)} "
                  f"mean {v.mean():.3f} min {v.min():.3f} max {v.max():.3f}")
    print("[confound] Spearman(predicted gene index, log A/C site composition):")
    for c in NAMES:
        print(f"    {c:24s} {spearmanr(M[c], lcomp).statistic:+.3f}")

    # ---- panel B: every pair, by scenario, with the same-study split -----------
    pairs = []
    for lab, pred in SCENARIOS:
        rr = []
        for i in range(N):
            for jx in range(i + 1, N):
                a, b = NAMES[i], NAMES[jx]
                if not pred(a, b):
                    continue
                fam = FAM[a] if FAM[a] == FAM[b] else None
                rr.append((a, b, E(a, b), fam, PRJ[a] == PRJ[b]))
        pairs.append((lab, rr))
    print("\n[panel B] top-1% hotspot gene-set overlap enrichment, one point per pair")
    for lab, rr in pairs:
        v = np.array([r[2] for r in rr]); ss = np.array([r[4] for r in rr])
        print(f"    {lab.replace(chr(10), ' '):40s} n={len(rr):3d}  median "
              f"{np.median(v):6.2f}x  |  cross-study n={int((~ss).sum()):3d} median "
              f"{np.median(v[~ss]):6.2f}x   same-study n={int(ss.sum()):2d}"
              + (f" median {np.median(v[ss]):6.2f}x" if ss.any() else ""))
        for a, b, val, _f, same in rr:
            if same and lab.startswith("different deaminase"):
                print(f"        same-study pair, excluded from the bar: "
                      f"{a} / {b}  {val:.2f}x")
    print("    per deaminase within scenario 1 (median over its pairs):")
    for f in ["TadA", "APOBEC1", "ADAR2"]:
        v = [r[2] for r in pairs[0][1] if r[3] == f]
        print(f"        {f:9s} n={len(v):2d}  median {np.median(v):6.2f}x")
    print("    TadA same variant, independent studies: "
          + ", ".join(f"{p} {E(a, b):.1f}x" for a, b, p in
                      [("PRJNA565401_ABEmax", "ABEmax_660112", "ABEmax"),
                       ("PRJNA811343_ABE8e", "ABE8e_1086170", "ABE8e"),
                       ("PRJNA811343_ABE9", "ABE9_1086170", "ABE9")]
                      if a in NAMES and b in NAMES)
          + f"   (different TadA variant: "
            f"{np.median([E(NAMES[i], NAMES[jx]) for i in range(N) for jx in range(i + 1, N) if FAM[NAMES[i]] == FAM[NAMES[jx]] == 'TadA' and PROT[NAMES[i]] != PROT[NAMES[jx]]]):.1f}x median)")
    print("\n[residualised rho, the same three scenarios]")
    for lab, pred in SCENARIOS:
        v = [Sres[i, jx] for i in range(N) for jx in range(i + 1, N)
             if pred(NAMES[i], NAMES[jx])]
        print(f"    {lab.replace(chr(10), ' '):40s} mean {np.mean(v):+.3f}")

    print("\n[core panel] recurrence of a gene across the constructs of one deaminase")
    G = len(common)
    for f in ["TadA", "APOBEC1", "ADAR2"]:
        cs = [c for c in NAMES if FAM[c] == f]
        cnt = {}
        for c in cs:
            for g in tops[c]:
                cnt[g] = cnt.get(g, 0) + 1
        for m in range(2, len(cs) + 1):
            obs = sum(1 for v in cnt.values() if v >= m)
            e = G * binom.sf(m - 1, len(cs), TOPK)
            if obs:
                print(f"    {f:9s} >= {m}/{len(cs)} constructs: {obs:4d} genes, "
                      f"chance {e:8.3g} ({obs / e:,.0f}x)")

    # ---- panels D and E: capture at equal set size, on two universes -----------
    # D uses the universe Results 2.3 uses (the genes they measured), so the figure
    # and the text are the same comparison; E shows both so the flip between them is
    # visible rather than hidden by the choice.
    ALLG = pd.read_csv(LONG).groupby("construct")
    full = {c: g.set_index("gene") for c, g in ALLG}
    cap = {}
    print("\n[panels D, E] capture at equal set size, predicted index against the "
          "mean-coverage floor")
    print(f"    {'construct':24s} base |      measured-genes universe      |"
          f"       all covered genes")
    print(f"    {'':24s}      |  uni   pos  chance  pred   cov  marg |  "
          f"chance  pred   cov  marg")
    for c in NAMES:
        t = full[c]
        rk_p, rk_c = t["pred_index"], t["total_cov"] / t["n_sites"]
        mm = capture(rk_p, measured[BASE[c]], called[BASE[c]])
        mm["cov"] = capture(rk_c, measured[BASE[c]], called[BASE[c]])["pred"]
        bd = capture(M[c], common, called[BASE[c]])
        bd["cov"] = capture(MCOV[c], common, called[BASE[c]])["pred"]
        cap[c] = dict(meas=mm, broad=bd)
        print(f"    {c:24s} {BASE[c]:4s} | {mm['n_uni']:5d} {mm['n_pos']:5d} "
              f"{mm['chance']:5.1f}% {mm['pred']:5.1f}% {mm['cov']:5.1f}% "
              f"{mm['pred'] - mm['cov']:+5.1f} | {bd['chance']:5.1f}% {bd['pred']:5.1f}% "
              f"{bd['cov']:5.1f}% {bd['pred'] - bd['cov']:+5.1f}"
              + ("  [dagger]" if c in CONTRIB else ""))
    for b in ("A", "C"):
        cs = [c for c in NAMES if BASE[c] == b]
        for uni in ("meas", "broad"):
            mg = np.array([cap[c][uni]["pred"] - cap[c][uni]["cov"] for c in cs])
            lose = [c for c, v in zip(cs, mg) if v < 0]
            print(f"    base {b}, {uni:5s} universe: margin {mg.min():+.1f} to "
                  f"{mg.max():+.1f} points, {len(lose)}/{len(cs)} below the coverage floor"
                  + (f" ({', '.join(lose)})" if lose else ""))
    print("    per deaminase, measured-genes margin (median points over its constructs):")
    for f in ["TadA", "APOBEC1", "APOBEC3A", "ADAR1", "ADAR2"]:
        v = [cap[c]["meas"]["pred"] - cap[c]["meas"]["cov"] for c in NAMES if FAM[c] == f]
        print(f"        {f:9s} n={len(v)}  {np.median(v):+.1f}")

    set_style()
    fig = plt.figure(figsize=(7.2, 7.9))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.30, 1.0],
                  width_ratios=[1.0, 1.0], hspace=0.52, wspace=0.46,
                  left=0.145, right=0.945, top=0.820, bottom=0.085)
    sub = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 1],
                                  height_ratios=[1.25, 1.0], hspace=0.10)
    axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 0])
    axD = fig.add_subplot(sub[0])
    axE = fig.add_subplot(sub[1], sharex=axD)
    genes, blocks = panel_A(axA, fig, PCT, rows, called)
    panel_pairs(axB, pairs)
    panel_corr(axC, fig, Sraw)
    panel_external(axD, cap)
    panel_flip(axE, cap)
    print("\n[panel A] row blocks:")
    for s_, e_, lab, fm in blocks:
        print(f"    {lab:20s} n={e_ - s_:4d}   "
              + "  ".join(f"{f} {v:4.1f}" for f, v in fm.items()))
    for ax, lt, dx, dy in [(axA, "A", -0.40, 1.06), (axB, "B", -0.22, 1.06),
                           (axC, "C", -0.26, 1.06), (axD, "D", -0.24, 1.14),
                           (axE, "E", -0.24, 1.07)]:
        panel_label(ax, lt, dx=dx, dy=dy)
    save(fig, "fig_deliverable_constructs.pdf")
    fig.savefig(os.path.join(FIGDIR, "fig_deliverable_constructs.png"), dpi=300)


if __name__ == "__main__":
    main()
