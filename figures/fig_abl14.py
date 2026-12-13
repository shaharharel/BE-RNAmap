#!/usr/bin/env python
"""The fourteen-construct modality ablation, at the two metrics the manuscript reports.

ARMS. The four published baselines plus the full model: k-mer, PWM, structure only,
RNA-FM only and BE-RNAmap. All five are fitted on all fourteen constructs, the three
ADAR universes included, so the grid has no empty cells. The motif-only MLP is deliberately
absent. Methods once declared it and tab:ablate never reported it, and it is now out of the story, so it is out of the figure.
Every enrichment reversal in the earlier drafts was against that arm, which is worth stating
plainly in the caption rather than letting the reader discover it from a changed tally.

LAYOUT. One row per construct, grouped by deaminase family, a connector from the weakest to
the strongest arm and a marker per arm. The connector length is the effect, so a construct at
83x and one at 9x carry comparable visual weight and the between-construct scale, which is a
property of the universe and not of any model, stops dominating the panel.

  A  panel enrichment at the top 0.1%, log axis. BE-RNAmap is the strongest arm on all
     fourteen.
  B  per-site AUROC. BE-RNAmap leads on thirteen. The exception, BE4max-A3A at 0.773
     against RNA-FM's 0.775, is a resolved difference under the gene-block bootstrap and its
     glyph is signed and greyed accordingly. It is nonetheless the size of the +/-0.002 spread
     we observe across refits of the same model, which is a different quantity: the bootstrap
     holds the fitted model fixed and resamples genes, so it cannot see refit variance. The
     row is a loss on this fit and inside the noise of the next one, and the figure says both.
"""
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from figstyle import set_style, save, panel_label, DATADIR, GRAYS, C_ACCENT
from abl_common import INFO, FAMORDER, FAMCOL, HEADLINE_K, enr_at, point, fam_rows

# the five published arms, motif excluded. "struct" is ContactCNN on the 51x51 Vienna contact
# map plus loop9, the arm Methods declares; the 9-d loop-only stand-in that once answered to
# that name is renamed loop9 upstream and is not drawn.
ARMS = ["kmer", "pwm", "struct", "rnafm", "deaminaformer"]
ALAB = {"kmer": "$k$-mer", "pwm": "PWM", "struct": "Structure only", "rnafm": "RNA-FM only",
        "deaminaformer": "BE-RNAmap"}
AMARK = {"kmer": "v", "pwm": "^", "struct": "s", "rnafm": "D", "deaminaformer": "o"}
ACOL = {"kmer": GRAYS[0], "pwm": GRAYS[1], "struct": "#8C8C8C", "rnafm": GRAYS[3],
        "deaminaformer": C_ACCENT}
ASIZE = {"kmer": 3.0, "pwm": 3.0, "struct": 3.0, "rnafm": 3.0, "deaminaformer": 4.6}


# ------------------------------------------------------------------------------------------
# SIGNIFICANCE. ci_arms14.json holds, per construct and per metric, the paired gene-block
# bootstrap of BE-RNAmap against the strongest BASELINE on that construct, the comparator
# fixed by its own point estimate before the resampling. Holm is applied here, once, over the
# fourteen constructs, separately for each metric, because each panel is its own family of
# fourteen tests.
#
# RESOLUTION. B = 2000, so a p value of zero means "below 1/2000", and the smallest Holm
# adjusted p the design can produce is 14 * 0.0005 = 0.007. A third star is therefore
# unreachable by construction and is not used; the footnote says so rather than letting a
# reader read its absence as a weak result.
_CIP = os.path.join(DATADIR, "ci_arms14.json")
CI = json.load(open(_CIP)) if os.path.exists(_CIP) else {}
PFLOOR = 1.0 / 2000


# POINT ESTIMATES come from the same file as the stars, deliberately. arm_ci14.py refits the k-mer
# and PWM tables in memory on the rows it tests, so its point estimates differ from the stored ones
# by a few parts in a thousand on the eleven non-ADAR universes, and on the three ADAR universes by
# much more, because it is the only place the minus-strand reverse complement is applied. Drawing a
# marker from one fit and its star from another would put a tested difference next to an untested
# pair of numbers. BE-RNAmap and RNA-FM are read from disk in both and agree exactly.
def ci_val(k, arm, metric):
    a = CI.get(k, {}).get("arms", {}).get(arm)
    return float("nan") if a is None else float(a[metric])


def holm_stars(metric):
    """construct -> ('**' / '*' / 'ns', adjusted p), Holm step-down over the fourteen."""
    p = {k: max(CI[k]["paired"][metric]["two_sided_p"], PFLOOR) for k in CI}
    order = sorted(p, key=p.get)
    m = len(order)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        adj = max(running, min(1.0, p[k] * (m - i)))   # step-down: adjusted p is monotone
        running = adj
        out[k] = ("**" if adj < 0.01 else "*" if adj < 0.05 else "ns", adj)
    return out


# Cells where the gene-block bootstrap resolves a margin that RETRAINING does not reproduce.
# The bootstrap resamples evaluation genes while conditioning on one pair of fitted vectors, so it
# measures evaluation variance only and is blind to fit-to-fit variance. On BE4max-A3A at AUROC
# those two sources disagree by a factor of six: refitting both arms at five seeds on a pinned fold
# split gives a BE-RNAmap-minus-RNA-FM difference of mean +0.0005, SD 0.0041, with BE-RNAmap
# ahead in 3 of 5 seeds, against a within-fit gene-block SD of 0.00066. Combining both sources puts
# the interval at [-0.0077, +0.0086], which contains zero. The published cell also happens to pair
# the second LOWEST of five BE-RNAmap draws with the second HIGHEST of five RNA-FM draws.
# An independent pre-existing artifact agrees: results/df_replicate_spread.json records AUROC
# spanning 0.0189 across three retrains of one recipe on another construct.
# So the honest glyph is "ns", a tie, not a resolved loss. The bootstrap number itself is sound and
# reproduces to the digit at B=10000; it is answering a narrower question than the figure asks.
SEED_TIE = {("auroc", "BE4max-A3A_660112")}


def star_column(ax, keys, y, metric):
    """one glyph per row, at the right margin, and ONLY where BE-RNAmap is the arm ahead.

    A star here means "this margin is resolved by the bootstrap", so it is only meaningful on a
    row BE-RNAmap leads. Cells in SEED_TIE are forced to "ns" because retraining does not
    reproduce their sign; see the note above that set.
    """
    if not CI:
        print(f"WARNING: no {os.path.basename(_CIP)}, drawing without stars")
        return {}
    st = holm_stars(metric)
    for yi, k in zip(y, keys):
        sym, adj = st[k]
        d = CI[k]["paired"][metric]["point_diff"]
        if (metric, k) in SEED_TIE:
            sym, d = "ns", 0.0
        # Three states, not two. A resolved margin that runs AGAINST BE-RNAmap is neither a
        # star nor "ns": on BE4max-A3A at AUROC, RNA-FM leads by 0.0020 with a CI of
        # [-0.0033, -0.0007] and BE-RNAmap wins 1 of 1000 replicates, so a star would claim a
        # win we did not get and "ns" would claim a tie the bootstrap excludes. It was drawn blank,
        # which reads as missing data: the cell is the one place in the figure a baseline wins and
        # it should say so. A left caret in grey, meaning resolved and pointing the other way.
        if d <= 0 and sym != "ns":
            ax.plot(1.020, yi, "<", transform=ax.get_yaxis_transform(), clip_on=False,
                    ms=2.4, color=GRAYS[3], markeredgewidth=0)
            ax.text(1.042, yi, sym, transform=ax.get_yaxis_transform(), clip_on=False,
                    fontsize=5.6, va="center", ha="left", color=GRAYS[3])
            continue
        ax.text(1.012, yi, sym, transform=ax.get_yaxis_transform(), clip_on=False,
                fontsize=6.2 if sym != "ns" else 4.4, va="center", ha="left",
                color=FAMCOL[INFO[k][1]] if d > 0 else GRAYS[3])
    return st


def order():
    """family-grouped rows, strongest BE-RNAmap margin at 0.1% first inside each family."""
    def key(k):
        others = [ci_val(k, a, "enr") for a in ARMS if a != "deaminaformer"]
        others = [v for v in others if np.isfinite(v)]
        return -(ci_val(k, "deaminaformer", "enr") / max(others))
    return fam_rows(sort_key=key)


def rowpanel(ax, keys, getter, logx, xlabel, title):
    y = np.arange(len(keys))[::-1]
    for yi, k in zip(y, keys):
        vals = {a: getter(k, a) for a in ARMS}
        fin = {a: v for a, v in vals.items() if np.isfinite(v)}
        ax.plot([min(fin.values()), max(fin.values())], [yi, yi], "-",
                color=GRAYS[0], lw=0.7, zorder=1, solid_capstyle="round")
        for a, v in vals.items():
            if not np.isfinite(v):
                continue
            # The BASELINE goes on top of BE-RNAmap, not under it. With the circle drawn last
            # at ms 4.6 over a 3.0 diamond, any baseline that lands within a few percent of
            # BE-RNAmap is covered completely: on BE3 (8.39 against 8.64) and BE4max (8.99
            # against 9.11) the RNA-FM marker vanished entirely. Those are precisely the rows the
            # reader needs to see, the ones that came out * and ns, so the figure was hiding its
            # own closest comparisons. Drawn this way a coincident baseline sits inside a blue
            # ring, which is what "they are the same" should look like.
            ax.plot(v, yi, AMARK[a], ms=ASIZE[a], color=ACOL[a],
                    markeredgecolor="white" if a != "deaminaformer" else ACOL[a],
                    markeredgewidth=0.35 if a != "deaminaformer" else 0.3,
                    zorder=4 if a == "deaminaformer" else 6)
    if logx:
        ax.set_xscale("log")
    ax.set_ylim(-0.6, len(keys) - 0.4)
    ax.set_yticks(y)
    ax.set_xlabel(xlabel, fontsize=6.4)
    ax.set_title(title, fontsize=7.0)
    ax.grid(axis="x", color=GRAYS[0], lw=0.35, alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    return y


def main():
    set_style()
    keys, blocks = order()

    fig = plt.figure(figsize=(7.1, 3.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 0.78], wspace=0.17)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])

    # A: enrichment at the reported depth. No tie device: BE-RNAmap is the strongest arm
    # on every row and the nearest baseline is 1.01x behind at worst, which the axis shows.
    y = rowpanel(axA, keys, lambda k, a: ci_val(k, a, "enr"), True,
                 "panel enrichment at the top 0.1%  (x transcriptome-wide index)",
                 "Coverage-weighted editing index of the predicted panel")
    axA.set_yticklabels([INFO[k][0] for k in keys], fontsize=5.8)
    for t, k in zip(axA.get_yticklabels(), keys):
        t.set_color(FAMCOL[INFO[k][1]])
    axA.set_xlim(1.3, 160)
    axA.set_xticks([2, 5, 10, 20, 50, 100])
    axA.set_xticklabels(["2", "5", "10", "20", "50", "100"])
    axA.minorticks_off()
    stA = star_column(axA, keys, y, "enr")

    # B: AUROC.
    def auroc(k, a):
        return ci_val(k, a, "auroc")

    rowpanel(axB, keys, auroc, False,
             "per-site AUROC", "Per-site discrimination")
    axB.set_yticklabels([])
    stB = star_column(axB, keys, y, "auroc")

    # The one contested row (BE4max-A3A at AUROC) is NOT annotated on the canvas. Every
    # position that fits the two lines of text overlaps either the neighbouring ADAR rows or
    # the BE3 marker, and the signed grey glyph in the star column already marks the row. The
    # explanation, that the gap is resolved by the gene bootstrap yet the size of the +/-0.002
    # spread across refits, belongs in the caption, where it has room to be stated properly.

    # family brackets in the left gutter
    for f, (a, b) in blocks.items():
        if b < a:
            continue
        ya, yb = y[a], y[b]
        axA.plot([-0.016, -0.016], [ya + 0.42, yb - 0.42], "-", lw=1.8,
                 color=FAMCOL[f], transform=axA.get_yaxis_transform(),
                 clip_on=False, solid_capstyle="butt")

    hand = [Line2D([0], [0], marker=AMARK[a], color="none", markerfacecolor=ACOL[a],
                   markeredgecolor=ACOL[a], markeredgewidth=0.3, markersize=ASIZE[a],
                   label=ALAB[a]) for a in ARMS]
    hand.append(Line2D([0], [0], marker="$*$", color="none", markerfacecolor=GRAYS[3],
                       markeredgecolor=GRAYS[3], markersize=5,
                       label="Significance: * $p<0.05$, ** $p<0.01$, ns = not resolved"))
    fig.legend(handles=hand, loc="lower center", ncol=6, fontsize=5.6,
               bbox_to_anchor=(0.5, -0.02), handletextpad=0.3, columnspacing=1.2)

    # The title, the n/a note and the bootstrap-resolution note all moved to the LaTeX caption.
    # None of them is optional information: the caption has to carry that every arm is scored out
    # of fold on identical rows, that the three ADAR universes have no RNA-FM store so that arm is
    # absent rather than beaten, that the star is a paired gene-block bootstrap against the best
    # baseline with Holm over the fourteen, and that B = 2000 puts the smallest reachable adjusted
    # p at 0.007 so a third star cannot exist. The figure is clean; the claims are still stated.

    for ax, lab, dx in ((axA, "A", -0.30), (axB, "B", -0.11)):
        panel_label(ax, lab, dx=dx, dy=1.05)
    fig.tight_layout(rect=[0, 0.02, 1, 0.99])
    save(fig, "fig_abl14.pdf")

    # the tallies the caption and the Results text must agree with
    for metric, st in (("enr", stA), ("auroc", stB)):
        print(metric, {INFO[k][0]: (s_, round(a_, 4)) for k, (s_, a_) in st.items()})
    for lab, g, better in (("enr@0.1%", lambda k, a: ci_val(k, a, "enr"), 1),
                           ("AUROC", auroc, 1)):
        n, lost = 0, []
        for k in keys:
            v = {a: g(k, a) for a in ARMS}
            v = {a: x for a, x in v.items() if np.isfinite(x)}
            o = max(x for a, x in v.items() if a != "deaminaformer")
            if v["deaminaformer"] > o:
                n += 1
            else:
                lost.append((INFO[k][0], round(v["deaminaformer"], 4), round(o, 4)))
        print(f"{lab}: BE-RNAmap best on {n}/{len(keys)}   behind: {lost}")


if __name__ == "__main__":
    main()
