#!/usr/bin/env python
"""Endogenous to base-editor transfer, matched deaminase only.

THE CLAIM. An editor whose deaminase has a human endogenous counterpart can be predicted by a
model that has never seen a base editor. An editor whose deaminase has no counterpart cannot,
because there is nothing to fit the endogenous model on in the first place.

SO THE PANEL SHOWS ONLY MATCHED PAIRS. The endogenous rAPOBEC1 model on the APOBEC editors and
the endogenous ADAR model on the ADAR editors. The eight TadA constructs collapse to a single
symbolic row with no bar: TadA was evolved in the laboratory and has no human substrate, so no
endogenous TadA model exists to score them with. That is the honest shape of the result.
Drawing the rAPOBEC1 model on a TadA row would put a number where the answer is that the
question has no input, and would invite the reader to compare it with the matched rows as
though it were the same kind of measurement.

THE MATCH IS AT THE ENZYME, NOT THE EDITOR CLASS, and the BE4max-A3A row is what shows it.
BE4max-A3A is a cytosine base editor exactly like BE3 and BE4max and differs only in carrying
APOBEC3A instead of rAPOBEC1. Scored with the rAPOBEC1 model it takes 0.61x, below the genome
wide index, where its two siblings take 4.89x and 4.17x: A3A prefers YTCA (86.1% of its sites
are TC) and rAPOBEC1 prefers AC in an AU-rich mooring context, so "APOBEC" is the wrong unit.
The row therefore carries its MATCHED model, fitted on endogenous APOBEC3A, as the bar, and the
mismatched rAPOBEC1 value as an open marker behind it. Every value is the mean over the five
folds of the endogenous training set, as in Supplementary Table S3. The gap between the two on one row, one
editor, one universe, is the cleanest statement of the claim in the panel.

THAT MATCHED MODEL IS FITTED SITES-DISJOINT. 3,523 of the 10,349 endogenous A3A positions occur
inside the BE4max-A3A universe, and the headline panel is the top 0.1%, only 4,890 rows, so a
model that merely memorised its training sites could have filled about half the panel without
generalising. Every position that appears in the universe is dropped from the fit, leaving 6,826
sites. The two rAPOBEC1 rows need no such surgery: none of the 968 rAPOBEC1 sites occurs in any
of the three APOBEC universes.

WHY A LOG AXIS, BARS FROM 1. The quantity is a ratio to the genome-wide index on the same rows,
so 1 is "no better than the index itself" and the comparison is multiplicative. Bars grow from
1, so the ink is the deviation and a failed transfer points left.

ROWS. Every row is the construct's full universe, 4.2M to 6.3M sites, the three ADAR rows
included (5.3M to 5.7M). Every reference was recomputed on exactly those rows.
"""
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

from figstyle import set_style, save, panel_label, DATADIR, GRAYS
from abl_common import INFO, FAMCOL

K = "0.1"                       # the depth the manuscript reports, as a JSON key

# construct -> the endogenous model whose deaminase matches it. Order is the order of the panel.
ROWS = [("PRJNA498063",       "endo_rAPOBEC1"),
        ("BE4max_660112",     "endo_rAPOBEC1"),
        ("BE4max-A3A_660112", "endo_A3A"),
        ("RtABE_1112529",     "endo_ADAR"),
        ("REPAIR_414340",     "endo_ADAR"),
        ("RECODE_1393754",    "endo_ADAR")]
SCOL = {"endo_rAPOBEC1": "#17A398", "endo_A3A": "#0B5D55", "endo_ADAR": "#A569BD"}

# the mismatched reference drawn behind a matched bar: construct -> the model that does NOT match
# The mismatched model on the BE4max-A3A row, at 0.47x. It is the strongest single control in
# the panel: the same rows, the wrong enzyme, landing BELOW the genome-wide index. The axis
# reaches down to 0.42 to hold it and no further, so the sub-1 region costs the panel almost
# nothing and carries the one value that makes the matched bars mean something.
GHOST = {"BE4max-A3A_660112": "endo_rAPOBEC1"}

D = json.load(open(os.path.join(DATADIR, "endo_panel14.json")))
CELLS = D["cells"]
TADA = [k for k, f in D["families"].items() if f == "TadA"]

# Just the enzyme. The site counts and the matched-control scheme moved to Methods: they
# describe how each model was fitted, which is not what this panel is for.
# The APOBEC1 source is fitted on MOUSE Apobec1 sites (Rosenberg 2011 + Blanc 2014) while the
# editors scored carry RAT APOBEC1, so the label must not read "rAPOBEC1": that is the editors'
# enzyme, not the model's training species. The species is given on all three for the contrast.
SLAB = {"endo_rAPOBEC1": "endogenous APOBEC1 model (mouse sites)",
        "endo_A3A": "endogenous APOBEC3A model (human sites)",
        "endo_ADAR": "endogenous ADAR model (human sites)"}

# THE NO-TRANSFER LINE IS NOT 1.0. The quantity is a coverage-WEIGHTED index over the top K%
# divided by the same index genome wide, so a ranker that merely prefers well-covered sites moves
# the ratio without knowing any biology: coverage alone reaches 2.45x on the BE4max-A3A universe,
# while a random ranking gives 0.90x. Drawing "no transfer" at 1.0 would let a bar at 2.8x read as
# transfer when it is the floor. The floor is a property of each universe's coverage distribution,
# so it is per row, and it is drawn per row. Computed by endo_floor.py on identical rows.
_FP = os.path.join(DATADIR, "endo_floors.json")
FLOOR = json.load(open(_FP)) if os.path.exists(_FP) else {}


def floor(k, kind="coverage"):
    f = FLOOR.get(k)
    return None if f is None else float(f[kind][K])


# THE REPORTED VALUE IS THE FOLD MEAN, not the single full-data fit. A top-0.1% index ratio is
# carried by a few thousand positions, so one fit is not a stable summary of it; endo_kfold_adar.py
# and endo_kfold_apobec.py refit each endogenous source on five gene- or locus-disjoint folds of its
# own training set and score the construct's full universe with each. Supplementary Table S3 reports
# the mean with the fold range, and this panel now draws the same quantity, with the range as a thin
# rule through the bar end. Falling back to the single fit would put a different number in the figure
# than in the table.
_KF = {}
for _f in ("endo_kfold_apobec.json", "endo_kfold_adar.json"):
    _p = os.path.join(DATADIR, _f)
    if not os.path.exists(_p):
        continue
    for _key, _v in json.load(open(_p))["summary"].items():
        # apobec keys are "<universe>|<source>"; adar keys are the universe alone (one source)
        _u, _, _s = _key.partition("|")
        _KF[(_u, _s or "endo_ADAR")] = _v


def folds(k, src):
    return _KF.get((k, src))


def val(k, src, field="enr"):
    f = folds(k, src)
    if field == "enr" and f is not None:
        return float(f["fold_mean_enr01"])
    s = CELLS[k]["scores"][src]
    return float(s["enr"][K]) if field == "enr" else float(s["auroc"])


def main():
    set_style()
    n = len(ROWS) + 1                           # the matched rows plus the symbolic TadA row
    y = np.arange(n)[::-1].astype(float)
    ytada = y[-1]

    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    for yi, (k, src) in zip(y, ROWS):
        v = val(k, src)
        ax.barh(yi, v - 1.0, height=0.56, left=1.0, color=SCOL[src],
                edgecolor="#222222", linewidth=0.5, zorder=3)
        right = v >= 1.0
        fd0 = folds(k, src)
        # the label sits clear of the fold rule, not across it
        xlab = (fd0["fold_max_enr01"] if (fd0 and right) else v)
        ax.text(xlab * (1.06 if right else 0.94), yi, f"{v:.2f}$\\times$", va="center",
                ha="left" if right else "right", fontsize=5.6, color="#222222", zorder=4)
        # the spread over the five fitted models, drawn as a rule rather than an error bar: it is a
        # range over folds, not a confidence interval, and must not be read as one.
        fd = folds(k, src)
        if fd is not None:
            ax.plot([fd["fold_min_enr01"], fd["fold_max_enr01"]], [yi, yi], "-",
                    color="#222222", lw=0.7, zorder=7, solid_capstyle="butt")
            for e in ("fold_min_enr01", "fold_max_enr01"):
                ax.plot([fd[e], fd[e]], [yi - 0.14, yi + 0.14], "-", color="#222222", lw=0.7,
                        zorder=7, solid_capstyle="butt")
        # the mismatched model on the same row, as an open marker rather than a second bar: it is
        # a reference for the matched value, not a second measurement competing with it.
        # The supervised ceiling on the SAME construct: BE-RNAmap fitted on that editor's own
        # labels, out of fold. Without it a bar is uninterpretable, because the reader cannot tell
        # whether the zero-shot model recovered most of the learnable signal or a sliver of it.
        # REPAIR and BE3 both look like modest bars and are not the same thing at all: BE3 reaches
        # 3.87x where supervision reaches 8.64x, while REPAIR reaches 1.63x where supervision
        # reaches 11.29x. The connector is the part of the gap NOT closed, so short is good.
        xv = val(k, "deaminaformer_exo")
        if np.isfinite(xv) and xv > v:
            ax.plot([v, xv], [yi, yi], "-", color=GRAYS[1], lw=0.6, zorder=2,
                    solid_capstyle="butt")
            ax.plot(xv, yi, "|", color="#222222", markersize=5.0, markeredgewidth=1.1, zorder=6)

        g = GHOST.get(k)
        if g is not None:
            gv = val(k, g)
            ax.plot(gv, yi, "o", ms=4.2, markerfacecolor="none", markeredgecolor=SCOL[g],
                    markeredgewidth=1.0, zorder=6)
            ax.text(gv * 1.14, yi, f"{gv:.2f}$\\times$", va="center", ha="left",
                    fontsize=5.0, color=SCOL[g], zorder=6)

    # the symbolic TadA row. No bar, because there is no model: an empty slot in the family
    # colour, and the reason written where a value would be.
    ax.barh(ytada, 0, height=0.56, left=1.0, color="none",
            edgecolor=FAMCOL["TadA"], linewidth=0.7, zorder=3)
    ax.text(1.06, ytada, "no endogenous TadA",
            va="center", ha="left", fontsize=5.6, color=FAMCOL["TadA"], zorder=4)

    # The per-row coverage floor, a white tick with a dark halo so one encoding reads both
    # inside the coloured bar and outside it, where the floor falls below 1.0. It cannot reuse
    # the black tick: that glyph marks the supervised ceiling, and two different quantities must
    # not share an encoding. Inside the bar, the ink between the floor and the bar end is the
    # part of the bar that is actually transfer. Ranking by coverage alone reaches 1.03x on
    # REPAIR and 2.45x on BE4max-A3A, so these bars are not measured against the 1.0 line and
    # the figure must not imply they are.
    if FLOOR:
        for yi, (k, _src) in zip(y, ROWS):
            fv = floor(k)
            if fv is None or not np.isfinite(fv):
                continue
            ax.plot([fv, fv], [yi - 0.28, yi + 0.28], "-",
                    color="white", lw=1.5, zorder=8, solid_capstyle="butt",
                    path_effects=[pe.withStroke(linewidth=2.3, foreground="#555555")])
    ax.axvline(1.0, color=GRAYS[1], lw=0.7, ls=(0, (1, 2)), zorder=2)
    ax.text(1.0, 1.004, "transcriptome-wide index", transform=ax.get_xaxis_transform(), fontsize=4.6,
            color=GRAYS[3], va="bottom", ha="center")

    # A BROKEN LOG AXIS, because one ceiling is 82.8x and the rest of the panel lives under 12x.
    # On a plain log axis to 100 the second decade eats half the width to carry a single tick, and
    # every bar that matters is squeezed into the left half. The scale below is log up to 10 and
    # then compressed by COMP, so the 10 to 100 decade occupies a third of the width it would
    # otherwise. The break is marked, because a compressed axis that does not announce itself is a
    # lie: distances to the right of the ".." are not comparable to distances to its left.
    COMP = 0.30

    def _fwd(x):
        l = np.log10(np.clip(np.asarray(x, float), 1e-9, None))
        return np.where(l <= 1.0, l, 1.0 + (l - 1.0) * COMP)

    def _inv(t):
        t = np.asarray(t, float)
        return 10.0 ** np.where(t <= 1.0, t, 1.0 + (t - 1.0) / COMP)

    ax.set_xscale("function", functions=(_fwd, _inv))
    ax.set_xlim(0.42, 90)
    _brk = float(_inv((_fwd(10.0) + _fwd(80.0)) / 2.0))
    ax.set_xticks([0.5, 1, 2, 5, 10, _brk, 80])
    ax.set_xticklabels(["0.5", "1", "2", "5", "10", "..", "80"])
    ax.minorticks_off()
    ax.set_ylim(-0.65, n - 0.35)
    ax.set_yticks(y)
    labs = [INFO[k][0] for k, _ in ROWS] + ["TadA editors"]
    fams = [INFO[k][1] for k, _ in ROWS] + ["TadA"]
    ax.set_yticklabels(labs, fontsize=6.2)
    for t, f in zip(ax.get_yticklabels(), fams):
        t.set_color(FAMCOL[f])
    ax.set_xlabel("Panel enrichment at the top 0.1%  (x transcriptome-wide index)",
                  fontsize=6.4)
    ax.grid(axis="x", color=GRAYS[0], lw=0.35, alpha=0.5, zorder=0)
    ax.set_axisbelow(True)

    # left-gutter brackets, one per block of rows that share a deaminase
    for a, b, f in ((0, 1, "rAPOBEC1"), (2, 2, "APOBEC3A"), (3, 4, "ADAR2"), (5, 5, "ADAR1"),
                    (6, 6, "TadA")):
        ax.plot([-0.016, -0.016], [y[a] + 0.46, y[b] - 0.46], "-", lw=1.8, color=FAMCOL[f],
                transform=ax.get_yaxis_transform(), clip_on=False, solid_capstyle="butt")

    hand = [plt.Rectangle((0, 0), 1, 1, color=SCOL[s], label=SLAB[s])
            for s in ("endo_rAPOBEC1", "endo_A3A", "endo_ADAR")]
    hand.append(Line2D([0], [0], marker="|", color="white", markeredgewidth=1.1,
                       markersize=5.0, linestyle="none", label="coverage-only reference",
                       path_effects=[pe.withStroke(linewidth=2.3, foreground="#555555")]))
    hand.append(Line2D([0], [0], marker="|", color="#222222", markeredgewidth=1.1,
                       markersize=5.0, linestyle="none", label="target-trained reference"))
    fig.legend(handles=hand, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=1,
               fontsize=5.6, handlelength=1.4, handletextpad=0.5, frameon=False)

    # Standalone figure now, not a panel of a composite: no letter.
#    panel_label(ax, "D", dx=-0.26, dy=1.09)
    fig.tight_layout(rect=[0, 0.175, 1, 0.99])
    save(fig, "fig_endo14.pdf")

    for k, src in ROWS:
        print(f"{INFO[k][0]:20s} {INFO[k][1]:9s} <- {src:14s} "
              f"enr@0.1% {val(k, src):5.2f}  auroc {val(k, src, 'a'):.3f}  n {CELLS[k]['n']:,}")
    print(f"TadA constructs with no endogenous counterpart: {len(TADA)}")


if __name__ == "__main__":
    main()
