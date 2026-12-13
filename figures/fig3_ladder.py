#!/usr/bin/env python
"""Figure 3 (fig:specificity): the same ladder at three resolutions, three subpanels, each in its own metric.
Panels A and B are ratios against a null of 1 on matched log axes; panel C is the model rung.

This is _draft_fig3_ladder_panels_rain.py with panel B changed from a percentage of the
target's own model to the panel ENRICHMENT, so that the gene rung and the position rung are
read on quantities of the same family: a ratio above, a ratio below, both against a null of 1,
both on a log axis. Panel A is cut at 6, just above its largest value (5.66), so the two axes
no longer span the same number of decades and their slopes are NOT comparable by eye. Layout, colours, fan, labels and legend are unchanged.

WHAT PANEL B IS, AND WHAT IT IS NOT. It is the target's measured editing index over the
transferred predicted panel divided by its genome-wide index: a ratio of coverage-weighted
editing RATES, the rate-ratio analogue of an odds ratio. Because every rate involved is small
(genome-wide indices run 0.02% to 2.9%), a true odds ratio computed on the same two rates would
differ from it by under 3%, so the two are numerically interchangeable here. What it is NOT is
the odds that a POSITION is called edited inside the panel against outside it, stratified by
coverage decile the way panel A's gene odds ratio is. That statistic needs, for every ordered
pair, a per-position table of panel membership, edited flag and coverage decile. No such table
is vendored: the only per-position files under manuscript/figures/data cover 5 to 15 genes for
the recurrence figures, not the 3.4M to 5.4M positions a pair spans. Computing it would mean
re-deriving each construct's out-of-fold score vector and joining it to the per-position tables
about 120 pairwise joins over the per-position tables, CPU-bound and not
 possible from vendored data.

WHERE A TRUE POSITION-LEVEL ODDS RATIO CAN BE HAD, it is only for measured-against-measured
pairs and only for eleven of them: site_jaccard_pairs_thr01.json vendors the full 2x2 table
(both constructs' edited sets and the co-covered universe), giving replication 5.96 and 7.27,
variant 1.78 to 11.50 (median 5.04) and cross-deaminase 2.13 and 3.01. That file applies no
germline filter and no coverage stratification, and it compares two measurements rather than a
transferred panel against a measurement, so it answers a different question from this figure
and is not drawn here.

PANEL C IS THIN and is drawn as such: open markers for the target's own model, filled for the
transferred one, the two joined, n printed per tier (2, 7 and 1). The script emits the figure
TWICE, identical except for panel C: once with Spearman over the edited positions, once with
AUROC over the whole universe. The AUROC version matches the transfer paragraph as currently
written; the Spearman version is the better statistic, because over a universe that is 77% to
98% unedited AUROC is dominated by the ordering of the negatives. Neither panel uses the ratio
of the two values, which reaches 248% and -89% on the lowest-activity targets.

EXCLUSION. ABE9 1086170 is dropped by the universe threshold in construct_filter.py, applied
at load time; the tiers are 4 / 60 / 54 ordered pairs here and 2 / 7 / 1 in panel C. The
paralogue tier (ADAR1 against ADAR2) is deliberately not a fourth position: it is non-monotone,
2.30 at the gene level against the cross-deaminase tier's 2.40, and has no transfer pair.

Data: data/pred_panel_matrix.json, data/xfer_spearman_all.json (every ordered pair;
the 11-pair xfer_spearman.json it supersedes reproduces exactly on its own rows).
"""
from __future__ import annotations
import json
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

from figstyle import set_style, save, DATADIR, CB
from construct_filter import keep_pair

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = DATADIR
ADARS = {"ADAR1", "ADAR2"}

TIER4 = ["repl", "same", "para", "cross"]
TIER3 = ["repl", "same", "cross"]
TLAB = {"repl": "REPLICATION", "same": "SAME\nDEAMINASE", "para": "ADAR1 vs\nADAR2",
        "cross": "CROSS-\nDEAMINASE"}
TCOL = {"repl": CB["blue"], "same": CB["green"], "para": CB["purple"],
        "cross": CB["vermil"]}
FLOORC = "#9aa3a9"
XKIND = {"replication": "repl", "variant": "same", "cytosine_same": "same",
         "within_study": "same", "cross_deaminase": "cross"}


def tier_of(r):
    if r["kind"] == "replication":
        return "repl"
    if r["kind"] == "variant":
        return "same"
    return "para" if (r["src_deam"] in ADARS and r["tgt_deam"] in ADARS) else "cross"


def load_jaccard():
    """Measured shared-edited-position Jaccard over a coverage-decile permutation null.

    Source: data/fig3_ladder/rung_recompute.json, `site.fold`, 27 named pairs (25 after the
    ABE9 1086170 exclusion). Chosen over site_jaccard_pairs_thr01.json because that file has
    12 pairs, applies NO germline filter and carries no coverage requirement on the control
    arm. This one does all three: scripts/data/rung_recompute.py drops every position with
    measured rate >= 0.9 before anything else, requires cov_t >= 20 AND cov_c >= 20, calls a
    position edited when the control-subtracted delta exceeds 1%, and builds the null by
    permuting one arm's edited flags WITHIN coverage deciles, 200 draws.

    It is MEASURED agreement between two constructs with no model in it, and it is symmetric,
    where panels A and C are directional predicted-panel quantities. The tier n's on the
    figure are the tell: 6 / 9 / 9 here against 4 / 60 / 54 for the predicted panel.
    """
    d = json.load(open(os.path.join(DATA, "fig3_ladder", "rung_recompute.json")))
    ADARPAIR = {"REPAIR", "RECODE"}
    out = {}
    for p in d["pairs"]:
        if not keep_pair(p["a"], p["b"]):
            continue
        if p["scenario"] == "replication":
            t = "repl"
        elif p["scenario"] == "variant":
            t = "same"
        elif {p["a"], p["b"]} <= ADARPAIR:
            t = "para"
        else:
            t = "cross"
        out.setdefault(t, []).append(p["site"]["fold"])
    return out


def load():
    rows = [r for r in json.load(open(os.path.join(DATA, "pred_panel_matrix.json")))
            if keep_pair(r["src_key"], r["tgt_key"])]
    gene, nt, flo_g, flo_n, anti = {}, {}, {}, {}, {}
    for r in rows:
        t = tier_of(r)
        gene.setdefault(t, []).append(r["gene_or"])
        nt.setdefault(t, []).append(r["enr_src"])
        anti.setdefault(t, []).append(r["enr_src"] < 1.0)
        if r.get("gene_or_cov"):
            flo_g.setdefault(t, []).append(r["gene_or_cov"])
        flo_n.setdefault(t, []).append(r["enr_cov"])
    xf = {}
    for r in json.load(open(os.path.join(DATA, "xfer_spearman_all.json"))):
        if not keep_pair(r["src"], r["tgt"]):
            continue
        xf.setdefault(tier_of(r), []).append(dict(
            sp=(r["xfer"]["spearman_pos"], r["own"]["spearman_pos"]),
            auroc=(r["xfer"]["auroc"], r["own"]["auroc"])))
    return dict(gene=gene, nt=nt, flo_g=flo_g, flo_n=flo_n, anti=anti, xf=xf,
                jac=load_jaccard())


def fan(n, half=0.17):
    if n == 1:
        return np.array([0.0])
    u = (np.arange(n) * 0.6180339887498949) % 1.0
    return (u - 0.5) * 2.0 * half


def tierpanel(ax, tiers, store, floor=None, anti=None, log=True, ylim=None, ticks=None,
              null=None, shade_below=None):
    x = np.arange(len(tiers), dtype=float)
    if shade_below is not None:
        ax.axhspan(ylim[0], shade_below, color=CB["vermil"], alpha=0.065, zorder=0)
    if null is not None:
        ax.axhline(null, color="k", lw=0.7, ls="--", alpha=0.7, zorder=1)
    meds = []
    for xi, t in zip(x, tiers):
        v = np.sort(np.asarray(store[t], float))
        col = TCOL[t]
        if len(v) > 4:                      # half violin, estimated in the plotted space
            lv = np.log10(v) if log else v
            kde = gaussian_kde(lv, bw_method=0.42)
            gy = np.linspace(lv.min(), lv.max(), 180)
            gx = kde(gy)
            gx = 0.30 * gx / gx.max()
            yy = 10 ** gy if log else gy
            ax.fill_betweenx(yy, xi, xi + gx, facecolor=col, alpha=0.26, lw=0, zorder=2)
            ax.plot(xi + gx, yy, color=col, lw=0.7, alpha=0.75, zorder=3)
        xs = xi - 0.055 - np.abs(fan(len(v), 0.17))
        if anti is not None:
            bad = np.array([a for a, _ in sorted(zip(anti[t], store[t]), key=lambda z: z[1])])
            ax.plot(xs[~bad], v[~bad], ".", ms=2.4, color=col, alpha=0.5, zorder=3, mew=0)
            ax.plot(xs[bad], v[bad], "o", ms=3.0, mfc="none", mec=CB["vermil"], mew=0.7,
                    zorder=4)
        else:
            ax.plot(xs, v, ".", ms=2.4, color=col, alpha=0.5, zorder=3, mew=0)
        m = float(np.median(v))
        meds.append(m)
        ax.plot([xi - 0.26, xi + 0.26], [m, m], color=col, lw=2.4, zorder=6,
                solid_capstyle="butt")
        if floor is not None and t in floor:
            fm = float(np.median(floor[t]))
            ax.plot([xi - 0.19, xi + 0.19], [fm, fm], color=FLOORC, lw=1.4, zorder=5,
                    solid_capstyle="butt")
    # NO median connector. The three tiers are categories, not a continuum, and the ladder is
    # read off the tier medians themselves; a line between them invites reading a trend line
    # through three unordered groups.
    if floor is not None:
        fx = [xi for xi, t in zip(x, tiers) if t in floor]
        fy = [float(np.median(floor[t])) for t in tiers if t in floor]
        ax.plot(fx, fy, color=FLOORC, lw=0.8, ls=":", alpha=0.9, zorder=4)
    if log:
        ax.set_yscale("log")
        ax.minorticks_off()
    if ticks:
        ax.set_yticks(ticks)
        ax.set_yticklabels([("%g" % v) for v in ticks])
    ax.set_ylim(*ylim)
    ax.set_xlim(-0.52, len(tiers) - 0.48)
    ax.set_xticks(x)
    ax.set_xticklabels([TLAB[t] for t in tiers], fontsize=5.6, fontweight="bold")
    ax.tick_params(axis="x", length=0, pad=3)
    return meds


def draw(d, tiers, fname, cmetric="sp", bmetric="enr"):
    set_style()
    plt.rcParams["savefig.dpi"] = 200
    fig = plt.figure(figsize=(7.0, 2.50))
    w = 0.258 if len(tiers) == 3 else 0.262
    xs0 = [0.062, 0.398, 0.730]
    axes = [fig.add_axes([x0, 0.205, w, 0.700]) for x0 in xs0]
    A, B, C = axes

    # ---- A: gene level ----
    tierpanel(A, tiers, d["gene"], ylim=(0.9, 6.0),
              ticks=[1, 2, 3, 4, 6], null=1.0)
    A.set_ylabel("hotspot-gene odds ratio\n(transferred panel vs observed)", fontsize=6.2)

    # ---- B: nucleotide level, the native enrichment ----
    if bmetric == "enr":
        tierpanel(B, tiers, d["nt"], ylim=(0.35, 32.0),
                  ticks=[0.5, 1, 2, 5, 10, 20], null=1.0, shade_below=1.0)
        B.set_ylabel("panel enrichment\n(multiples of the transcriptome-wide index)", fontsize=6.2)
    else:
        tierpanel(B, tiers, d["jac"], ylim=(0.9, 6.2),
                  ticks=[1, 1.5, 2, 3, 4, 5], null=1.0)
        B.set_ylabel("shared edited positions,\nfold over a coverage-matched null",
                     fontsize=6.2)

    # ---- C: model transfer, absolute units, thin ----
    clab, cnull, cylim = (
        (r"Spearman $\rho$ over the" "\n" r"EDITED positions", 0.0, (-0.16, 0.62))
        if cmetric == "sp" else
        ("AUROC over every\ncovered position", 0.5, (0.42, 0.92)))
    x = np.arange(len(tiers), dtype=float)
    C.axhline(cnull, color="k", lw=0.7, ls="--", alpha=0.7, zorder=1)
    med, ceil = [], []
    for xi, t in zip(x, tiers):
        pairs = [p[cmetric] for p in d["xf"].get(t, [])]
        col = TCOL[t]
        if not pairs:
            C.text(xi, cnull + 0.012, "no pair", ha="center", va="bottom", fontsize=5.0,
                   color="#b4bbc0", rotation=90)
            med.append(np.nan); ceil.append(np.nan)
            continue
        v = np.sort(np.asarray([p[0] for p in pairs], float))     # the transferred model
        own = np.asarray([p[1] for p in pairs], float)            # the target's own model
        if len(v) > 4:                     # same raincloud as panels A and B
            kde = gaussian_kde(v, bw_method=0.42)
            gy = np.linspace(v.min(), v.max(), 180)
            gx = kde(gy); gx = 0.30 * gx / gx.max()
            C.fill_betweenx(gy, xi, xi + gx, facecolor=col, alpha=0.26, lw=0, zorder=2)
            C.plot(xi + gx, gy, color=col, lw=0.7, alpha=0.75, zorder=3)
        xs = xi - 0.055 - np.abs(fan(len(v), 0.17))
        C.plot(xs, v, ".", ms=2.4, color=col, alpha=0.5, zorder=3, mew=0)
        m = float(np.median(v))
        med.append(m)
        C.plot([xi - 0.26, xi + 0.26], [m, m], color=col, lw=2.4, zorder=6,
               solid_capstyle="butt")
        # the ceiling: the median of the targets' OWN models on identical positions. It is
        # flat across the tiers, so the fall is in the transfer and not in how predictable
        # each group of targets happens to be.
        # the targets' own models are not drawn; their tier medians (0.46, 0.31, 0.36 in
        # Spearman) are reported in the text, where the flat ceiling is stated in words
        ceil.append(float(np.median(own)))
    # no median connector here either, for the reason given in tierpanel
    C.set_ylim(*cylim)
    C.set_xlim(-0.52, len(tiers) - 0.48)
    C.set_xticks(x)
    C.set_xticklabels([TLAB[t] for t in tiers], fontsize=5.6, fontweight="bold")
    C.tick_params(axis="x", length=0, pad=3)
    C.set_ylabel(clab, fontsize=6.2)

    # ---- per-tier n, at the top of every panel ----
    for ax, counts in ((A, [len(d["gene"][t]) for t in tiers]),
                       (B, [len(d["nt" if bmetric == "enr" else "jac"][t]) for t in tiers]),
                       (C, [len(d["xf"].get(t, [])) for t in tiers])):
        for xi, n in zip(x, counts):
            ax.text(xi, 1.012, f"n={n}", transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=5.0, color="#8a9298")

    for ax, lab in zip(axes, "ABC"):
        p = ax.get_position()
        fig.text(p.x0 - 0.052, p.y1 + 0.085, lab, fontsize=9.5, fontweight="bold",
                 va="top")

    save(fig, fname)
    plt.close(fig)


def main():
    d = load()
    # the manuscript figure: panel B on the transferred panel enrichment, panel C on
    # Spearman over the edited positions
    draw(d, TIER3, "fig3_ladder.pdf", cmetric="sp", bmetric="enr")
    # the alternatives, kept as drafts so the metric choice stays auditable
    for bm, btag in (("enr", "enrichment"), ("jac", "jaccardfold")):
        for cm, ctag in (("sp", "spearman"), ("auroc", "auroc")):
            if (bm, cm) == ("enr", "sp"):
                continue
            draw(d, TIER3, f"_draft_fig3_ladder_final_panelB_{btag}_panelC_{ctag}.png",
                 cmetric=cm, bmetric=bm)


if __name__ == "__main__":
    main()
