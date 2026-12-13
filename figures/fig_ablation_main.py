#!/usr/bin/env python
"""The ablation figure: depth, then two head-to-head panels at a depth we can defend.

WHY IT IS BUILT THIS WAY. The manuscript's headline operating point, the top 0.1%, is the one
depth at which BE-RNAmap does not win: on two ABEmax universes a local motif MLP ranks
better, and seed replicates show BE-RNAmap's 0.1% enrichment has a retrain sd of 1.4 against
a seed-mean gap of 3.97, so that cell is both contested and the least reproducible in the table.
Quietly reporting 1% instead would be cherry-picking. So depth is made an explicit axis (panel A),
the crossover is shown, and only then is the head-to-head drawn at 1%, where every arm's retrain
spread has collapsed below 0.2 and BE-RNAmap wins almost everywhere.

Panels
  A  BE-RNAmap minus the best single-modality arm, against panel depth, one line per
     construct. Zero line. Lines still below zero at 0.1% are the exceptions, and they are
     labelled rather than hidden.
  B  Enrichment at 1%: best arm -> BE-RNAmap, one dumbbell per construct.
  C  Per-site AUROC, same dumbbell. The metric where the case is strongest (11/11 vs motif).

Dumbbells, not grouped bars: the LENGTH of the segment is the effect, so a construct at 86x and
one at 9x carry comparable visual weight and the between-construct scale stops dominating.

Data: arms_matched.json + kmerpwm_matched.json + capture_curves.json (11 constructs, five arms)
and adar_matched.json (3 ADAR constructs, four arms; no RNA-FM store exists for them).
"""
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from figstyle import set_style, save, panel_label, DATADIR, GRAYS, C_ACCENT, CB

M = json.load(open(os.path.join(DATADIR, "arms_matched.json")))
KP = json.load(open(os.path.join(DATADIR, "kmerpwm_matched.json")))
AD = json.load(open(os.path.join(DATADIR, "adar_matched.json")))
CV = json.load(open(os.path.join(DATADIR, "capture_curves.json")))

INFO = {
    "PRJNA565401_ABEmax":     ("ABEmax 565401", "TadA"),
    "ABEmax_660112":          ("ABEmax 660112", "TadA"),
    "PRJNA811343_ABE8e":      ("ABE8e 811343", "TadA"),
    "ABE8e_1086170":          ("ABE8e 1086170", "TadA"),
    "PRJNA811343_ABE9":       ("ABE9 811343", "TadA"),
    "PRJNA811343_ABE9.1":     ("ABE9.1 811343", "TadA"),
    "miniABEmax-V82G_565401": ("miniABEmax-V82G", "TadA"),
    "E59A-V106W_660634":      ("ABEmax-E59A/V106W", "TadA"),
    "PRJNA498063":            ("BE3 498063", "rAPOBEC1"),
    "BE4max_660112":          ("BE4max 660112", "rAPOBEC1"),
    "BE4max-A3A_660112":      ("BE4max-A3A", "APOBEC3A"),
    "RtABE_1112529":          ("ADAR2DD-E488Q 1112529", "ADAR2"),
    "REPAIR_414340":          ("REPAIRv1 414340", "ADAR2"),
    "RECODE_1393754":         ("MCP-ADAR1dd 1393754", "ADAR1"),
}
FAMORDER = ["TadA", "rAPOBEC1", "APOBEC3A", "ADAR2", "ADAR1"]
FAMCOL = {"TadA": "#C0392B", "rAPOBEC1": "#17A398", "APOBEC3A": "#7E2954",
          "ADAR2": "#8E44AD", "ADAR1": "#6A4C93"}
BASE = ["kmer", "pwm", "motif", "rnafm"]
ALAB = {"kmer": "$k$-mer", "pwm": "PWM", "motif": "Motif MLP", "rnafm": "RNA-FM only",
        "deaminaformer": "BE-RNAmap"}
KEYS = sorted(INFO, key=lambda k: (FAMORDER.index(INFO[k][1]), INFO[k][0]))
DEPTHS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]


def enr_at(k, arm, K):
    """enrichment for one arm at panel depth K%, whichever artifact holds that construct."""
    if k in AD:
        d = AD[k]["arms"].get(arm)
        if not d:
            return np.nan
        r = [x for x in d["depth"] if x["K"] == K]
        return r[0]["enr"] if r else np.nan
    c = CV.get(k, {}).get("curves", {}).get(arm)
    if not c:
        return np.nan
    r = [x for x in c["pct"] if x["K"] == K]
    return r[0]["enr"] if r else np.nan


def point(k, arm, metric):
    """AUROC / Spearman, from whichever artifact holds the construct."""
    if k in AD:
        return AD[k]["arms"].get(arm, {}).get(metric, np.nan)
    if arm in ("kmer", "pwm"):
        return KP.get(k, {}).get(arm, {}).get(metric, np.nan)
    return M[k]["policies"]["nogerm"].get(arm, {}).get(metric, np.nan)


def best_base(k, getter):
    """the strongest single-modality arm for this construct, and which it was."""
    v = {a: getter(k, a) for a in BASE}
    v = {a: x for a, x in v.items() if np.isfinite(x)}
    if not v:
        return np.nan, None
    a = max(v, key=v.get)
    return v[a], a


def main():
    set_style()
    fig = plt.figure(figsize=(7.5, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.0, 1.0], wspace=0.34)

    # ---------------- A: margin against depth -------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    for k in KEYS:
        y = [enr_at(k, "deaminaformer", K) - best_base(k, lambda kk, a: enr_at(kk, a, K))[0]
             for K in DEPTHS]
        ax.plot(DEPTHS, y, "-", lw=0.9, color=FAMCOL[INFO[k][1]], alpha=0.8,
                marker="o", ms=1.8)
        if y[DEPTHS.index(0.1)] < 0:          # name the constructs that lose at 0.1%
            ax.annotate(INFO[k][0], (0.1, y[DEPTHS.index(0.1)]), fontsize=4.0,
                        xytext=(2, -4), textcoords="offset points", color=FAMCOL[INFO[k][1]])
    ax.axhline(0, color="k", lw=1.0, zorder=3)
    ax.axvline(1.0, color=CB["grey"], lw=0.8, ls=":", zorder=1)
    ax.set_xscale("log")
    ax.set_xlabel("panel depth (% of positions)", fontsize=5.8)
    ax.set_ylabel("BE-RNAmap minus best single-modality arm\n(enrichment)", fontsize=5.8)
    ax.set_title("Margin depends on panel depth", fontsize=6.4)
    ax.tick_params(labelsize=5.2)
    ax.legend(handles=[Line2D([0], [0], color=FAMCOL[f], lw=1.4, label=f) for f in FAMORDER],
              fontsize=4.4, loc="lower right", framealpha=0.9)

    # ---------------- B and C: dumbbells ------------------------------------------------
    panels = [("enrichment at 1% panel", lambda k, a: enr_at(k, a, 1.0), "deaminaformer"),
              ("per-site AUROC", lambda k, a: point(k, a, "auroc"), "deaminaformer")]
    y = np.arange(len(KEYS))[::-1]
    for pi, (title, getter, full) in enumerate(panels):
        ax = fig.add_subplot(gs[0, pi + 1])
        nwin = 0
        for yi, k in zip(y, KEYS):
            b, barm = best_base(k, getter)
            d = getter(k, full)
            if not (np.isfinite(b) and np.isfinite(d)):
                continue
            nwin += d > b
            ax.plot([b, d], [yi, yi], "-", color=CB["grey"], lw=0.9, zorder=1)
            ax.plot(b, yi, "o", ms=3.0, color=GRAYS[2], markeredgecolor="k",
                    markeredgewidth=0.25, zorder=2)
            ax.plot(d, yi, "o", ms=4.0, color=C_ACCENT if d > b else "#D1495B",
                    markeredgecolor="k", markeredgewidth=0.3, zorder=3)
        ax.set_ylim(-0.7, len(KEYS) - 0.3)
        ax.set_yticks(y)
        ax.set_yticklabels([INFO[k][0] for k in KEYS], fontsize=4.8)
        for t, k in zip(ax.get_yticklabels(), KEYS):
            t.set_color(FAMCOL[INFO[k][1]])
        ax.set_title(f"{title}\nBE-RNAmap ahead on {nwin} of {len(KEYS)}", fontsize=6.2)
        ax.tick_params(axis="x", labelsize=5.2)
        if pi == 0:
            ax.set_xlabel("enrichment over genome-wide index", fontsize=5.6)
        else:
            ax.set_xlabel("AUROC", fontsize=5.6)
    fig.legend(handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor=GRAYS[2], markeredgecolor="k",
               ms=4, label="best single-modality arm"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_ACCENT, markeredgecolor="k",
               ms=4, label="BE-RNAmap ahead"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#D1495B", markeredgecolor="k",
               ms=4, label="BE-RNAmap behind")],
        fontsize=4.8, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Modality ablation across fourteen constructs, scored on identical rows",
                 fontsize=7.6)
    fig.tight_layout(rect=[0, 0.045, 1, 0.93])
    for i, a in enumerate(fig.axes[:3]):
        panel_label(a, "ABC"[i], dx=-0.22, dy=1.05)
    save(fig, "fig_ablation14_main.pdf")

    # a short console ledger, so the figure's claims are checkable without opening it
    for lab, getter in (("enr@0.1%", lambda k, a: enr_at(k, a, 0.1)),
                        ("enr@1%", lambda k, a: enr_at(k, a, 1.0)),
                        ("AUROC", lambda k, a: point(k, a, "auroc"))):
        w = [k for k in KEYS if getter(k, "deaminaformer") > best_base(k, getter)[0]]
        print(f"{lab:10} BE-RNAmap ahead of the best arm on {len(w)}/{len(KEYS)}"
              f"   losses: {[INFO[k][0] for k in KEYS if k not in w]}")


if __name__ == "__main__":
    main()
