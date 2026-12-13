#!/usr/bin/env python
"""Fig 2 (fig:enrichment) - a model-selected panel concentrates the observed
editing index across all TEN editor constructs.

Rebuilt to the committed manuscript Supplementary Table~\\ref{tab:panel} values
(canonical), replacing the stale GCS-recomputed curves (which read CBE @0.1% as
~7x / t.c 964; the canonical retrain confirms 9.46x / t.c 750). Small multiples,
one per construct, so the figure matches the caption's "seven constructs" claim.

For each construct we plot the observed editing-index enrichment (panel index /
transcriptome-wide index) versus top-K% (0.1 / 0.5 / 1 / 5). The three constructs with a
matched untreated control (ABE 565401, CBE 498063, ADAR RtABE) also show the
control enrichment curve (stays near 1x for the engineered DNA editors; RtABE's
control is itself enriched, which is why its index is a treated-minus-control
delta). The top-0.1% headline multiple and, where available, the treated/control
fold are annotated. Colors follow the per-deaminase house palette (TadA red,
APOBEC teal, ADAR purple). Model score RANKS/SELECTS only; it never enters the
index numerator or denominator.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from figstyle import (set_style, save, panel_label,
                      C_TADA, C_APOBEC, C_ADAR, CB)

K = np.array([0.1, 0.5, 1.0, 5.0])

# tab:panel: (title, class-color, global%, enr[4], control-enr[4] or None, tc@0.1 or None)
PANELS = [
    ("ABE  (565401, ABEmax / TadA)", C_TADA, 0.480,
     [31.91, 14.53, 10.89, 5.80], [0.71, 0.77, 0.68, 0.78], 1048),
    ("CBE  (498063, BE3 / APOBEC1)", C_APOBEC, 1.94,
     [8.64, 7.60, 7.07, 5.40], [1.06, 0.99, 1.08, 1.11], 510),
    ("ADAR  (RtABE / ADAR2)", C_ADAR, 0.0205,
     [11.95, 9.34, 7.06, 4.27], [6.17, 3.45, 2.69, 2.14], None),
    ("ADAR editor  (RECODE)", C_ADAR, 0.474,
     [9.06, 7.05, 6.17, 4.46], [1.03, 1.28, 1.23, 1.21], None),
    ("ADAR editor  (REPAIR)", C_ADAR, 0.413,
     [11.45, 8.95, 7.92, 5.33], [4.14, 2.01, 1.80, 1.43], None),
]

# The three PRJNA811343 TadA constructs are NOT transcribed by hand: they are read from the
# canonical OOF JSONs, so the figure and tab:panel cannot drift apart. "Canonical" here means the
# same settings as every other full-universe row (--subsample 0 --train-cap 400000 --epochs 20,
# batch size from the arch), which is why the October pass is not reused: it ran at the trainer's
# default cap of 1.5M and fell back to bs=2048 after an OOM, so its enrichments are not comparable.
# ABEmax is re-run under the same settings as a control and its enrichment is checked against the
# committed 34.83x below; a mismatch means the three new panels are NOT comparable and the figure
# refuses to build rather than quietly mixing two training regimes.
from construct_filter import keep_construct  # noqa: E402

EXTRA = [  # filtered below by the universe threshold in construct_filter.py
    ("ABE  (811343, ABE8e / TadA)",  C_TADA, "PRJNA811343_ABE8e"),
    ("ABE  (811343, ABE9 / TadA)",   C_TADA, "PRJNA811343_ABE9"),
    ("ABE  (811343, ABE9.1 / TadA)", C_TADA, "PRJNA811343_ABE9.1"),
    # Five constructs added 2026-10-24. Their universes are built by REUSING the matching donor
    # feature store (position-level features, so a join rather than a recomputation), which is
    # why each panel is a subset of the donor universe; the reuse fraction is in each universe's
    # reuse_summary.json and belongs in the caption.
    ("ABE  (1086170, ABE8e / TadA)",        C_TADA,   "ABE8e_1086170"),
    ("ABE  (660112, ABEmax / TadA)",        C_TADA,   "ABEmax_660112"),
    ("CBE  (660112, BE4max / APOBEC1)",     C_APOBEC, "BE4max_660112"),
    ("CBE  (660112, BE4max-A3A / APOBEC3A)", C_APOBEC, "BE4max-A3A_660112"),
    # Added for the revision. The two SECURE variants are the triage test: each is a published
    # low-RNA-off-target redesign of a construct ALREADY in the panel, scored against the same
    # control, so the measured burden ordering is known in advance and external to this model.
    # ABEmax-E59A/V106W is the ABEmax backbone carrying TadA E59A and TadA* V106W (SRA sample
    # "E59A_V106W(star)"; benchmarked as ABEmaxAW in Li et al. 2021, the study behind PRJNA660634).
    # Measured: miniABEmax-V82G 0.0892% against ABEmax 0.4928% (5.5x down), and E59A/V106W 0.1908%
    # against ABE8e 2.7647% in PRJNA811343 (14.5x down). Both orderings come out right, and both
    # ENRICHMENT values come out LOWER than the parent's, which is the point: enrichment is a
    # within-editor concentration measure and does not rank editors by burden.
    ("ABE  (565401, miniABEmax-V82G / TadA)", C_TADA,   "miniABEmax-V82G_565401"),
    ("ABE  (660634, ABEmax-E59A/V106W / TadA)", C_TADA,  "E59A-V106W_660634"),
    # PRJNA528561 (BE3) was acquired as a better-powered cytosine replication arm and is NOT
    # plotted: it fails the pre-stated exclusion rule that removed AncBE4max. Treated 0.0826%
    # against control 0.0628% (1.3x), on/off 2.1x, and its top out-of-fold trinucleotide is ACG in
    # both the treated and the control arm. Its pentanucleotide floor (1.10x) also falls below its
    # trinucleotide floor (2.13x), the too-few-edited-positions inversion. Excluded, documented in
    # the tab:panel notes; the likely cause is that the study profiles long-term clonal lines.
]
EXTRA = [e for e in EXTRA if keep_construct(e[2])]
# A construct whose panel is not yet computed is SKIPPED rather than faked: the figure must never
# show a curve that does not exist. load_canon returns None and main() drops it with a warning.
# Both SECURE panels are now computed, so this set is empty and every listed panel must resolve.
OPTIONAL: set = set()
CONTROL_UNI = ("PRJNA565401_ABEmax", 31.91)   # (universe, committed top-0.1% enrichment)
CANON_TOL = 0.08                               # 8% band: retrain noise on this panel is ~1.7 sd of 1.6x


def load_canon(d, uni):
    """Return (global_index%, [enr at 0.1/0.5/1/5]) from a canonical OOF json, or None."""
    import json, os
    # The PRJNA811343 three were re-run under an explicit "_canon" tag; the six added later are
    # written by the standard trainer under the same settings, so accept either name.
    p = os.path.join(d, f"uni_{uni}_attn2L_logmse_canon.json")
    if not os.path.exists(p):
        p = os.path.join(d, f"uni_{uni}_attn2L_logmse.json")
    if not os.path.exists(p):
        return None
    j = json.load(open(p))
    by_k = {r["K"]: r["enr"] for r in j["rows"]}
    if not all(k in by_k for k in (0.1, 0.5, 1.0, 5.0)):
        return None
    return j["global_index"], [by_k[k] for k in (0.1, 0.5, 1.0, 5.0)]


def load_ctrl(d, uni):
    """Control enrichment curve and top-0.1% treated/control fold, or (None, None).

    PRJNA811343 ships an untreated arm (SRR18176987, Cas9n-P2A-GFP) that the universe build left
    out, so these three panels would otherwise print n/a in the one column that distinguishes
    editor-induced deamination from germline variation. Scored separately and loaded here.
    """
    import json, os
    p = os.path.join(d, f"ctrl_{uni}.json")
    if not os.path.exists(p):
        return None, None
    j = json.load(open(p))
    by_k = {r["K"]: r for r in j["rows"]}
    if not all(k in by_k for k in (0.1, 0.5, 1.0, 5.0)):
        return None, None
    return [by_k[k]["enr_c"] for k in (0.1, 0.5, 1.0, 5.0)], round(by_k[0.1]["tc"])


def draw(ax, title, col, glob, enr, ctrl, tc, show_leg=False):
    enr = np.array(enr, float)
    ax.plot(K, enr, "-o", ms=3.2, color=col, label="model-ranked panel")
    if ctrl is not None:
        ax.plot(K, np.array(ctrl, float), "--D", ms=2.6, color=C_CTRL,
                label="untreated control")
    ax.axhline(1.0, color="k", lw=0.5, ls="-", alpha=0.4)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([0.1, 0.5, 1, 5])
    ax.set_xticklabels(["0.1", "0.5", "1", "5"], fontsize=6.2)
    # BE4max-A3A reaches 80x at top-0.1%, so the old 55x ceiling clipped it off the axes.
    ax.set_ylim(0.11, 150)   # headroom below so the corner annotation clears the control curve
    ax.set_yticks([1, 3, 10, 30, 100])
    ax.set_yticklabels(["1", "3", "10", "30", "100"], fontsize=6.2)
    # Titles are long enough that, centred on a narrow axis, they run past the axes and collide
    # with the next panel's letter. Break at the parenthesis so each line fits its own cell.
    ax.set_title(title, fontsize=6.5, linespacing=1.3)
    # headline @0.1%
    ax.annotate(f"{enr[0]:.1f}x", (K[0], enr[0]), textcoords="offset points",
                xytext=(3, 3), fontsize=7.2, fontweight="bold", color=col)
    txt = f"global {glob:.3g}%"
    if tc is not None:
        txt += f"\nt/c@0.1% = {tc}x"
    # A construct whose untreated control is enriched AT LEAST AS MUCH as its treated sample has no
    # editor-specific concentration: the panel found background (germline, mapping) that both arms
    # share. Saying so on the panel is better than leaving a reader to compare two curves by eye.
    if ctrl is not None and ctrl[0] >= enr[0]:
        ax.text(0.5, 0.92, "no editor signal\n(control $\\geq$ treated)", transform=ax.transAxes,
                ha="center", va="top", fontsize=5.2, color=CB["vermil"], fontweight="bold")
    ax.text(0.97, 0.03, txt, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=5.6, color=CB["grey"])
    if show_leg:
        ax.legend(loc="upper right", fontsize=5.2, handlelength=1.1)


# Untreated-control colour. Neutral grey, not a palette hue: the three palette colours carry
# deaminase family, so a coloured control curve competes with that coding. Grey reads as
# background in every panel and needs no legend entry of its own beyond the one line style.
C_CTRL = "#858585"


def main():
    import argparse, sys
    ap = argparse.ArgumentParser()
    # The per-universe panel JSONs this figure needs are VENDORED, so the default build needs
    # no VM: phase4_panels holds uni_<universe>_attn2L_logmse[_canon].json and ctrl_<u>.json
    # for every construct plotted here. Pass --canon-dir at the scored universes to rebuild from the
    # scratch disk instead, which is the only way to pick up a panel that has just been recomputed.
    ap.add_argument("--canon-dir",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "phase4_panels"),
                    help="directory holding uni_<universe>_attn2L_logmse[_canon].json")
    a = ap.parse_args()

    panels = list(PANELS)
    ctl = load_canon(a.canon_dir, CONTROL_UNI[0])
    if ctl is None:
        sys.exit(f"refusing to build: no canonical control run for {CONTROL_UNI[0]} in "
                 f"{a.canon_dir}; the three 811343 panels would not be comparable to the other seven")
    got, want = ctl[1][0], CONTROL_UNI[1]
    if abs(got - want) / want > CANON_TOL:
        sys.exit(f"refusing to build: canonical control {CONTROL_UNI[0]} gives {got:.2f}x at top-0.1%, "
                 f"outside {CANON_TOL:.0%} of the committed {want}x. The canonical settings do not "
                 f"reproduce the published panel, so nothing downstream should be plotted.")
    print(f"[control] {CONTROL_UNI[0]} canonical {got:.2f}x vs committed {want}x: OK")
    for title, col, uni in EXTRA:
        c = load_canon(a.canon_dir, uni)
        if c is None:
            if uni in OPTIONAL:
                print(f"[pending] {uni}: panel not computed yet, omitted from this build")
                continue
            sys.exit(f"refusing to build: canonical run for {uni} not found in {a.canon_dir}")
        glob, enr = c
        ctrl, tc = load_ctrl(a.canon_dir, uni)
        print(f"[new] {uni:22s} global {glob:.4f}%  enr {['%.2f' % e for e in enr]}"
              + (f"  ctrl {['%.2f' % x for x in ctrl]}  t/c@0.1% {tc}x" if ctrl else "  (no control)"))
        panels.append((title, col, glob, enr, ctrl, tc))

    set_style()
    # Layout: ONE ROW BLOCK PER DEAMINASE, and within a block the constructs built on the same
    # editor sit next to each other, so a reader compares like with like by moving horizontally and
    # changes enzyme by moving vertically. The nine TadA constructs need two rows of five; APOBEC1,
    # APOBEC3A and ADAR each take one. A title listed in BLOCKS that no panel supplies is a build
    # error rather than a silent hole, and a panel no block claims is one too.
    BLOCKS = [
        ("TadA\n(adenine editors)", C_TADA, [
            "ABE  (565401, ABEmax / TadA)",
            "ABE  (660112, ABEmax / TadA)",
            "ABE  (565401, miniABEmax-V82G / TadA)",
            "ABE  (811343, ABE8e / TadA)",
            "ABE  (1086170, ABE8e / TadA)",
            "ABE  (660634, ABEmax-E59A/V106W / TadA)",
            "ABE  (811343, ABE9 / TadA)",
            "ABE  (811343, ABE9.1 / TadA)",
        ]),
        ("APOBEC1\n(cytosine editors)", C_APOBEC, [
            "CBE  (498063, BE3 / APOBEC1)",
            "CBE  (660112, BE4max / APOBEC1)",
        ]),
        ("APOBEC3A", C_APOBEC, [
            "CBE  (660112, BE4max-A3A / APOBEC3A)",
        ]),
        ("ADAR", C_ADAR, [
            "ADAR  (RtABE / ADAR2)",
            "ADAR editor  (REPAIR)",
            "ADAR editor  (RECODE)",
        ]),
    ]
    # The row label carries the deaminase, so each panel title need only name its construct and
    # study; the long keys stay as the join keys so nothing downstream has to change.
    SHORT = {
        "ABE  (565401, ABEmax / TadA)": "ABEmax\n(565401)",
        "ABE  (660112, ABEmax / TadA)": "ABEmax\n(660112)",
        "ABE  (565401, miniABEmax-V82G / TadA)": "miniABEmax-V82G\n(565401)",
        "ABE  (811343, ABE8e / TadA)": "ABE8e\n(811343)",
        "ABE  (1086170, ABE8e / TadA)": "ABE8e\n(1086170)",
        "ABE  (660634, ABEmax-E59A/V106W / TadA)": "ABEmax-E59A/V106W\n(660634)",
        "ABE  (811343, ABE9 / TadA)": "ABE9\n(811343)",
        "ABE  (811343, ABE9.1 / TadA)": "ABE9.1\n(811343)",
        "CBE  (498063, BE3 / APOBEC1)": "BE3\n(498063, APOBEC1)",
        "CBE  (660112, BE4max / APOBEC1)": "BE4max\n(660112, APOBEC1)",
        "CBE  (660112, BE4max-A3A / APOBEC3A)": "BE4max-A3A\n(660112, APOBEC3A)",
        "ADAR  (RtABE / ADAR2)": "ADAR2DD-E488Q\n(1112529)",
        "ADAR editor  (REPAIR)": "REPAIRv1\n(414340)",
        "ADAR editor  (RECODE)": "MCP-ADAR1dd\n(1393754)",
    }
    by_title = {p[0]: p for p in panels}
    wanted = [t for _, _, ts in BLOCKS for t in ts]
    missing = [t for t in wanted if t not in by_title]
    unclaimed = [t for t in by_title if t not in wanted]
    if missing or unclaimed:
        sys.exit(f"refusing to build: layout and data disagree.\n  missing from data: {missing}\n"
                 f"  not placed by any block: {unclaimed}")

    # A block of n panels occupies ceil(n / ncol) rows; APOBEC1 and APOBEC3A share one row because
    # they are one chemistry read out by two different enzymes, which is the figure's sharpest
    # within-row contrast.
    ncol = 5
    rows = [["ABE  (565401, ABEmax / TadA)", "ABE  (660112, ABEmax / TadA)",
             "ABE  (565401, miniABEmax-V82G / TadA)", "ABE  (811343, ABE8e / TadA)",
             "ABE  (1086170, ABE8e / TadA)"],
            ["ABE  (660634, ABEmax-E59A/V106W / TadA)", "ABE  (811343, ABE9 / TadA)",
             "ABE  (811343, ABE9.1 / TadA)"],
            ["CBE  (498063, BE3 / APOBEC1)", "CBE  (660112, BE4max / APOBEC1)",
             "CBE  (660112, BE4max-A3A / APOBEC3A)"],
            ["ADAR  (RtABE / ADAR2)", "ADAR editor  (REPAIR)", "ADAR editor  (RECODE)"]]
    nrow = len(rows)
    # Drawn at the printed size (the float is \linewidth, not 0.60\linewidth), so each panel is
    # about twice the area it had in the 4-wide grid and the point sizes below are true points.
    # 1.55 rather than 1.72 per row: at \linewidth the taller version pushed the (long) caption
    # past the bottom margin and into the page number. Height is trimmed instead of scaling the
    # whole figure down with includegraphics, so the point sizes below stay true points.
    fig = plt.figure(figsize=(7.1, 1.55 * nrow))
    gs = fig.add_gridspec(nrow, ncol, hspace=0.62, wspace=0.34,
                          left=0.095, right=0.965, top=0.935, bottom=0.075)
    axf, letters = [], "ABCDEFGHIJKLMNOPQR"
    for r, titles in enumerate(rows):
        for c, title in enumerate(titles):
            ax = fig.add_subplot(gs[r, c])
            t, col, glob, enr, ctrl, tc = by_title[title]
            draw(ax, SHORT[title], col, glob, enr, ctrl, tc, show_leg=False)
            panel_label(ax, letters[len(axf)], dx=-0.30, dy=1.26)
            if c == 0:
                ax.set_ylabel("index enrichment\n(panel / transcriptome-wide)", fontsize=6.2)
            axf.append(ax)
    # Family labels down the left edge, each centred on its own block of rows.
    for lab, col, span in (("TadA\n(adenine)", C_TADA, (0, 1)), ("APOBEC", C_APOBEC, (2, 2)),
                           ("ADAR", C_ADAR, (3, 3))):
        y0 = gs[span[1], 0].get_position(fig).y0
        y1 = gs[span[0], 0].get_position(fig).y1
        fig.text(0.012, (y0 + y1) / 2, lab, rotation=90, va="center", ha="left",
                 fontsize=7.0, fontweight="bold", color=col, linespacing=1.2)

    # One shared x label: per-panel labels are wider than a single axis, so on the right-hand
    # column they ran off the canvas.
    fig.supxlabel("top-$K$% of model-ranked sites", fontsize=7.0, y=0.012)

    from matplotlib.lines import Line2D  # noqa: E402
    # the legend sits in the empty cells at the right of the two middle rows,
    # centred in that block rather than trailing the last row
    ax = fig.add_subplot(gs[1:3, 3:5]); ax.axis("off")
    # One section. Colour alone carries the deaminase family, and the single grey dashed entry
    # carries the control, so there is no second key to cross-reference. The ADAR-specific
    # background correction is explained in the caption rather than in a footnote here.
    handles = [
        Line2D([0], [0], color=C_TADA, lw=2.0, marker="o", ms=4, label="TadA  (ABE)"),
        Line2D([0], [0], color=C_APOBEC, lw=2.0, marker="o", ms=4, label="APOBEC  (CBE)"),
        Line2D([0], [0], color=C_ADAR, lw=2.0, marker="o", ms=4, label="ADAR  (A-to-I)"),
        Line2D([0], [0], color=C_CTRL, lw=1.6, ls="--", marker="D", ms=3.2,
               label="Untreated control"),
    ]
    leg = ax.legend(handles=handles, title="Editor-associated editing",
                    loc="center", bbox_to_anchor=(0.5, 0.55), frameon=False,
                    fontsize=6.2, title_fontsize=6.6, handlelength=2.0,
                    labelspacing=0.6, borderaxespad=0.0)
    leg.get_title().set_fontweight("bold")
    # No tight_layout: the gridspec already carries explicit margins and row spacing, and
    # tight_layout would undo the left gutter the family labels live in.
    save(fig, "fig2_enrichment.pdf")


if __name__ == "__main__":
    main()
