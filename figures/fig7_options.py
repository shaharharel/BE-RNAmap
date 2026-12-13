#!/usr/bin/env python
"""Three candidate rebuilds of Figure 7 (fig:consequence) on the fourteen constructs.

Section 2.4 currently reports one row per editor class from one representative construct each.
This renders the same analyses, run per construct, three ways so the layout can be chosen on
sight rather than argued about:

  fig7_optA_pooled.pdf   one axis per question, every construct a point, families side by side
  fig7_optB_bars.pdf     the current figure's layout, each bar replaced by fourteen with CIs
  fig7_optC_forest.pdf   forests sharing one construct axis + enrichment against activity

Data: manuscript/figures/data/sweep14_consequence.json (reproduce/analyses/sweep14.py) and
global_index14.json (each construct's genome-wide measured editing index).
"""
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from figstyle import set_style, save, panel_label, DATADIR, C_TADA, C_APOBEC, C_ADAR, CB

D = json.load(open(os.path.join(DATADIR, "sweep14_consequence.json")))
GI = json.load(open(os.path.join(DATADIR, "global_index14.json")))

FAMCOL = {"TadA": C_TADA, "rAPOBEC1": C_APOBEC, "APOBEC3A": "#7E2954",
          "ADAR1": C_ADAR, "ADAR2": "#6A4C93"}
FAMORDER = ["TadA", "ADAR2", "ADAR1", "rAPOBEC1", "APOBEC3A"]
# constructs grouped by deaminase, most-characterised first inside each family
KEYS = sorted(D, key=lambda k: (FAMORDER.index(D[k]["deaminase"]), -GI.get(k, 0)))


def cell(k, script, name):
    v = D[k].get(script, {}).get("cells", {}).get(name)
    return v if isinstance(v, (int, float)) else np.nan


def ci(k, script, name):
    """(lo, hi) when the analysis kept an interval, else (nan, nan)."""
    m = D[k].get(script, {}).get("meta", {}) or {}
    src = m.get("ci") or {}
    if name == "cmc":
        src = {"cmc": m.get("cmc_ci")} if m.get("cmc_ci") else {}
    r = src.get(name) or {}
    c = r.get("CI95") if isinstance(r, dict) else None
    return (c[0], c[1]) if c else (np.nan, np.nan)


# The deaminases that edit cytosine: only these can create a premature stop codon, so only these
# have a defined stop-gain enrichment (see option_A).
CYTOSINE_FAMS = {"rAPOBEC1", "APOBEC3A"}

# (label, script, cell, null value, log axis)
METRICS = [
    ("Stop-gain\n(top 0.1%,\ncytosine only)", "consequence", "stopgain.0.1%", 1.0, False),
    ("Missense\n(top 0.1%)",       "consequence", "missense.0.1%", 1.0, False),
    ("ClinVar P/LP\n(top 1%)",     "pathogenic",  "clinvar.top1",  1.0, True),
    ("gnomAD common\n(top 1%)",    "pathogenic",  "gnomad.common", 1.0, True),
    ("COSMIC-CMC\nrecurrent",      "cancer",      "cmc",           1.0, True),
    ("TSG burden\n(OncoKB)",       "cancer",      "tsg.oncokb",    1.0, False),
]


def _fam_legend(ax, loc="upper right", fs=5.0):
    from matplotlib.lines import Line2D
    h = [Line2D([0], [0], marker="o", color="w", markerfacecolor=FAMCOL[f],
                markeredgecolor="k", markersize=4.6, label=f)
         for f in FAMORDER if any(D[k]["deaminase"] == f for k in KEYS)]
    ax.legend(handles=h, loc=loc, fontsize=fs, handlelength=0.8, ncol=1,
              borderaxespad=0.3, handletextpad=0.3, framealpha=0.9)


# ---------------------------------------------------------------- option A: pooled
def option_A():
    """Two rows of three. One row of six put six axes across a 7.4 inch canvas, so at
    journal-column width the points, the family names and the tick labels were all at or
    below the legible floor. Same data, same analyses, same per-construct points and
    per-family medians; only the grid, the type sizes and the panel F range change.
    """
    set_style()
    fig, axgrid = plt.subplots(2, 3, figsize=(7.2, 4.7))
    axes = axgrid.ravel()
    rng = np.random.default_rng(0)
    for pi, (ax, (lab, script, name, null, logx)) in enumerate(zip(axes, METRICS)):
        panel_label(ax, "ABCDEF"[pi], dx=-0.33, dy=1.13)
        for fi, fam in enumerate(FAMORDER):
            ks = [k for k in KEYS if D[k]["deaminase"] == fam]
            if not ks:
                continue
            # A STOP CODON CANNOT BE MADE BY A-to-I. The stop-gain cell is 0.0 for every adenine
            # editor, which is not a measured absence of enrichment but an undefined comparison:
            # TAA, TAG and TGA are reached from a cytosine, so only the cytosine editors have a
            # numerator here. Plotting the zeros put eleven constructs on the null line as though
            # they had been tested and found clean.
            if name.startswith("stopgain") and fam not in CYTOSINE_FAMS:
                ax.text(fi, null, "n/a", ha="center", va="bottom", fontsize=6.0,
                        color=CB["grey"], rotation=90, zorder=3)
                continue
            vals = np.array([cell(k, script, name) for k in ks], float)
            x = fi + (rng.random(len(ks)) - 0.5) * 0.45
            ax.scatter(x, vals, s=26, color=FAMCOL[fam], edgecolor="k",
                       linewidth=0.3, zorder=3, clip_on=False)
            good = np.isfinite(vals)
            if good.sum():
                ax.plot([fi - 0.32, fi + 0.32], [np.median(vals[good])] * 2,
                        color=FAMCOL[fam], lw=1.8, zorder=2)
        ax.axhline(null, color="k", lw=0.7, ls="--", alpha=0.7)
        if logx:
            ax.set_yscale("log")
            ax.set_yticks([0.5, 1, 2, 3])
            ax.set_yticklabels(["0.5", "1", "2", "3"], fontsize=6.2)
            ax.minorticks_off()
            ax.set_ylim(0.45, 3.4)
        elif name == "tsg.oncokb":
            # The TSG values run 1.002 to 1.171. Auto-scaled, a 17% excess on one construct
            # fills the axis and a 3% median reads as a result, which is the opposite of what
            # this panel reports. Drawn on the same 0.5 to 2.0 range as the other linear
            # panels, the flatness is visible as flatness.
            ax.set_ylim(0.5, 2.0)
            ax.set_yticks([0.5, 1.0, 1.5, 2.0])
            ax.set_yticklabels(["0.5", "1", "1.5", "2"], fontsize=6.2)
        ax.set_xticks(range(len(FAMORDER)))
        ax.set_xticklabels(FAMORDER, rotation=35, ha="right", fontsize=6.0)
        ax.set_xlim(-0.6, len(FAMORDER) - 0.4)
        ax.set_title(lab.replace("\n", " "), fontsize=7.0)
        ax.tick_params(axis="y", labelsize=6.2)
    for ax in axgrid[:, 0]:
        ax.set_ylabel("Enrichment relative to matched reference", fontsize=6.6,
                      labelpad=2.0)
    # families are named on the x axis of every panel, so no legend is needed, and the caption
    # carries what a figure title would have said
    fig.tight_layout(rect=[0, 0, 1, 0.945], h_pad=2.6, w_pad=1.8)
    save(fig, "fig7_consequence14.pdf")


# ------------------------------------------------- option A3: one row of three (reviewer cut)
def option_A3(out="fig7_consequence14_3panel.pdf"):
    """Stop-gain, ClinVar and COSMIC only, in a single row.

    Three of the six panels in option_A report near-null results that the text already defers to
    the supplementary tables: missense sits at expectation for most datasets, gnomAD is a
    population-frequency control, and TSG burden runs 1.002 to 1.171. Dropping them leaves the
    three panels that carry a deaminase-specific difference. Same data, same cells, same nulls
    and the same per-family medians as option_A; only the grid and the type sizes change, so the
    two figures are directly comparable panel for panel.
    """
    set_style()
    keep = [METRICS[0], METRICS[2], METRICS[4]]          # stop-gain, ClinVar P/LP, COSMIC-CMC
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    rng = np.random.default_rng(0)                        # same seed as option_A: identical jitter
    for pi, (ax, (lab, script, name, null, logx)) in enumerate(zip(axes, keep)):
        panel_label(ax, "ABC"[pi], dx=-0.26, dy=1.14)
        # A-to-I cannot reach TAA, TAG or TGA, so stop-gain is undefined for the adenine editors.
        # Rather than printing three "n/a" placeholders, the stop-gain panel simply does not carry
        # those categories: its title and the caption both say cytosine only, so an axis tick with
        # nothing above it is dead ink that invites the reader to look for a missing measurement.
        fams = [f for f in FAMORDER if f in CYTOSINE_FAMS] if name.startswith("stopgain") \
            else FAMORDER
        for fi, fam in enumerate(fams):
            ks = [k for k in KEYS if D[k]["deaminase"] == fam]
            if not ks:
                continue
            vals = np.array([cell(k, script, name) for k in ks], float)
            x = fi + (rng.random(len(ks)) - 0.5) * 0.45
            ax.scatter(x, vals, s=26, color=FAMCOL[fam], edgecolor="k",
                       linewidth=0.3, zorder=3, clip_on=False)
            good = np.isfinite(vals)
            if good.sum():
                ax.plot([fi - 0.32, fi + 0.32], [np.median(vals[good])] * 2,
                        color=FAMCOL[fam], lw=1.8, zorder=2)
        ax.axhline(null, color="k", lw=0.7, ls="--", alpha=0.7)
        if logx:
            ax.set_yscale("log")
            ax.set_yticks([0.5, 1, 2, 3])
            ax.set_yticklabels(["0.5", "1", "2", "3"], fontsize=6.2)
            ax.minorticks_off()
            ax.set_ylim(0.45, 3.4)
        ax.set_xticks(range(len(fams)))
        ax.set_xticklabels(fams, rotation=35, ha="right", fontsize=6.0)
        ax.set_xlim(-0.6, len(fams) - 0.4)
        ax.set_title(lab.replace("\n", " "), fontsize=7.0)
        ax.tick_params(axis="y", labelsize=6.2)
    axes[0].set_ylabel("Enrichment relative to\nmatched reference", fontsize=6.6, labelpad=2.0)
    fig.tight_layout(rect=[0, 0, 1, 0.93], w_pad=1.8)
    save(fig, out)


# ------------------------------------------------------- option B: current layout, 14 bars
def option_B():
    set_style()
    fig = plt.figure(figsize=(7.4, 5.6))
    gs = GridSpec(2, 2, figure=fig, hspace=0.95, wspace=0.26)
    panels = [("Protein consequence (top 0.1%)", [("stop-gain", "consequence", "stopgain.0.1%"),
                                                  ("missense", "consequence", "missense.0.1%")]),
              ("Clinical and human variation", [("ClinVar P/LP", "pathogenic", "clinvar.top1"),
                                                ("gnomAD common", "pathogenic", "gnomad.common")]),
              ("Cancer drivers", [("TSG OncoKB", "cancer", "tsg.oncokb"),
                                  ("TSG CGC", "cancer", "tsg.cgc")]),
              ("COSMIC-CMC recurrent alleles", [("CMC", "cancer", "cmc")])]
    for pi, (title, series) in enumerate(panels):
        ax = fig.add_subplot(gs[pi // 2, pi % 2])
        n = len(series)
        w = 0.8 / n
        x = np.arange(len(KEYS))
        for si, (slab, script, name) in enumerate(series):
            vals = np.array([cell(k, script, name) for k in KEYS], float)
            los = np.array([ci(k, script, name)[0] for k in KEYS], float)
            his = np.array([ci(k, script, name)[1] for k in KEYS], float)
            cols = [FAMCOL[D[k]["deaminase"]] for k in KEYS]
            xp = x - 0.4 + w * (si + 0.5)
            ax.bar(xp, vals, w, color=cols, edgecolor="k", linewidth=0.25,
                   alpha=1.0 if si == 0 else 0.45)
            ok = np.isfinite(los)
            if ok.any():
                ax.errorbar(xp[ok], vals[ok],
                            yerr=[vals[ok] - los[ok], his[ok] - vals[ok]],
                            fmt="none", ecolor="k", elinewidth=0.5, capsize=1.0)
        ax.axhline(1.0, color="k", lw=0.7, ls="--", alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([D[k]["display"] for k in KEYS], rotation=90, fontsize=4.6)
        ax.set_title(title + ("   (solid / pale: " + " / ".join(s[0] for s in series) + ")"
                              if n > 1 else ""), fontsize=6.4)
        ax.set_ylabel("vs matched null", fontsize=6)
        ax.tick_params(axis="y", labelsize=5.4)
        panel_label(ax, "ABCD"[pi], dx=-0.10)
    save(fig, "fig7_optB_bars.pdf")


# ------------------------------------------- option C: forests on a shared construct axis
def option_C():
    set_style()
    fig = plt.figure(figsize=(7.4, 4.8))
    gs = GridSpec(1, 4, figure=fig, wspace=0.16, width_ratios=[1.15, 1, 1, 1.25])
    show = [("Stop-gain (0.1%)", "consequence", "stopgain.0.1%", (0, 1.65), [0, 0.5, 1, 1.5]),
            ("ClinVar P/LP (1%)", "pathogenic", "clinvar.top1", (0.6, 3.2), [1, 2, 3]),
            ("COSMIC-CMC", "cancer", "cmc", (0.6, 3.2), [1, 2, 3])]
    y = np.arange(len(KEYS))[::-1]
    for ai, (title, script, name, xlim, xticks) in enumerate(show):
        ax = fig.add_subplot(gs[0, ai])
        for yi, k in zip(y, KEYS):
            v = cell(k, script, name)
            lo, hi = ci(k, script, name)
            c = FAMCOL[D[k]["deaminase"]]
            if np.isfinite(lo):
                ax.plot([lo, hi], [yi, yi], color=c, lw=1.1, zorder=2)
            if np.isfinite(v):
                ax.plot(v, yi, "o", color=c, ms=4.0, markeredgecolor="k",
                        markeredgewidth=0.35, zorder=3)
            else:
                ax.text(np.mean(xlim), yi, "n/a", ha="center", va="center",
                        fontsize=4.4, color=CB["grey"])
        ax.axvline(1.0, color="k", lw=0.7, ls="--", alpha=0.7)
        ax.set_ylim(-0.7, len(KEYS) - 0.3)
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{t:g}" for t in xticks], fontsize=5.4)
        ax.set_title(title, fontsize=6.4)
        if ai == 0:
            ax.set_yticks(y)
            ax.set_yticklabels([D[k]["display"] for k in KEYS], fontsize=5.2)
            for t, k in zip(ax.get_yticklabels(), KEYS):
                t.set_color(FAMCOL[D[k]["deaminase"]])
        else:
            ax.set_yticks([])
        panel_label(ax, "ABC"[ai], dx=-0.22 if ai == 0 else -0.08)

    # D: does consequence enrichment track how active the construct is?
    ax = fig.add_subplot(gs[0, 3])
    for k in KEYS:
        g = GI.get(k)
        v = cell(k, "cancer", "cmc")
        if g is None or not np.isfinite(v):
            continue
        ax.plot(g, v, "o", color=FAMCOL[D[k]["deaminase"]], ms=4.4,
                markeredgecolor="k", markeredgewidth=0.35)
    ax.axhline(1.0, color="k", lw=0.7, ls="--", alpha=0.7)
    ax.set_xscale("log")
    ax.set_xlabel("genome-wide editing index (%)", fontsize=5.8)
    ax.set_ylabel("COSMIC-CMC enrichment", fontsize=5.8)
    ax.set_title("Consequence vs activity", fontsize=6.4)
    ax.tick_params(labelsize=5.4)
    _fam_legend(ax, loc="upper left", fs=4.6)
    panel_label(ax, "D", dx=-0.16)
    save(fig, "fig7_optC_forest.pdf")


if __name__ == "__main__":
    option_A()
    option_A3()
    option_B()
    option_C()
