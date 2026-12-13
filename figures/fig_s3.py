#!/usr/bin/env python
"""fig_s3.py -- Figure S3: optimization robustness, in two panels.

A. Training dynamics. Fourteen small train/held-out AUROC curves over the 30-epoch retraining
   runs, with the published 20-epoch budget marked. Mean over the five gene-grouped test folds.
B. Hyper-parameter sensitivity. One column per perturbed setting, one small dot per dataset,
   plotted as the change in pooled out-of-fold AUROC against that dataset's OWN reference
   configuration. The reference is each construct's published cell, so a construct contributes a
   dot to every column except the one it was published at: that is why the bs2048 and bs6144
   columns are short (published batch size is 2,048 for the three PRJNA811343 constructs and
   6,144 for the other eleven, and learning rate is 2e-3 throughout).

WHY A STRIP PLOT AND NOT A TABLE. The claim is about the DISTRIBUTION of changes, that nearly all
of them are small, and a table of 112 signed numbers makes the reader do that aggregation by eye.
The column medians carry the claim and the individual dots keep the exceptions visible rather than
averaged away: ABEmax-E59A/V106W at the highest learning rate, and BE4max-A3A gaining at the
smallest batch sizes.

The vertical axis is deliberately fixed and symmetric, so the eye reads distance from zero rather
than from the data range, and the zero line is the reference configuration itself.

All 112 cells are written to a CSV alongside the figure, since the figure shows the distribution
but not the individual values.
"""
import argparse, csv, glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import set_style, C_ACCENT, CB

FIGDIR = os.environ.get("BERNAMAP_FIGURE_OUT",
                        os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
PUB_EPOCH = 20

NICE = {"PRJNA565401_ABEmax": "ABEmax (PRJNA565401)", "PRJNA498063": "BE3 (PRJNA498063)",
        "PRJNA811343_ABE8e": "ABE8e (PRJNA811343)", "PRJNA811343_ABE9": "ABE9 (PRJNA811343)",
        "PRJNA811343_ABE9.1": "ABE9.1 (PRJNA811343)", "ABEmax_660112": "ABEmax (PRJNA660112)",
        "ABE8e_1086170": "ABE8e (PRJNA1086170)", "BE4max_660112": "BE4max (PRJNA660112)",
        "BE4max-A3A_660112": "BE4max-A3A (PRJNA660112)",
        "miniABEmax-V82G_565401": "miniABEmax-V82G (PRJNA565401)",
        "E59A-V106W_660634": "ABEmax-E59A/V106W (PRJNA660634)",
        "RECODE": "MCP-ADAR1dd (PRJNA1393754)", "REPAIR": "REPAIRv1 (PRJNA414340)",
        "PRJNA1112529": "ADAR2DD-E488Q (PRJNA1112529)"}

ORDER = ["PRJNA565401_ABEmax", "ABEmax_660112", "miniABEmax-V82G_565401", "E59A-V106W_660634",
         "PRJNA811343_ABE8e", "ABE8e_1086170", "PRJNA811343_ABE9", "PRJNA811343_ABE9.1",
         "PRJNA498063", "BE4max_660112", "BE4max-A3A_660112",
         "REPAIR", "RECODE", "PRJNA1112529"]

# published configuration per construct: (batch size, learning rate)
PUBCFG = {n: (2048 if "811343" in n else 6144, 2e-3) for n in ORDER}

LR_CELLS = [("lr5e-4", "$5\\times10^{-4}$"), ("lr1e-3", "$10^{-3}$"),
            ("lr4e-3", "$4\\times10^{-3}$"), ("lr8e-3", "$8\\times10^{-3}$")]
BS_CELLS = [("bs512", "512"), ("bs1024", "1{,}024"), ("bs2048", "2{,}048"),
            ("bs4096", "4{,}096"), ("bs6144", "6{,}144")]


def two_line(lab):
    """'ABEmax (PRJNA565401)' -> two lines. A one-line title collides at this panel width."""
    i = lab.rfind(" (")
    return lab if i < 0 else lab[:i] + "\n" + lab[i + 1:]


def mean_of(res, side, key):
    M = [[e[side][key] for e in f["epochs"]] for f in res["per_fold"]]
    return np.nanmean(np.array(M, dtype=float), axis=0)


def ep20(path):
    """pooled out-of-fold AUROC at the published epoch, or None if the run is short."""
    r = json.load(open(path))
    p = r.get("pooled") or []
    if len(p) < PUB_EPOCH or p[PUB_EPOCH - 1].get("auroc") is None:
        return None
    return r, float(p[PUB_EPOCH - 1]["auroc"])


def load(curvedir):
    """construct -> {tag: (result, ep20 auroc)}; tag 'BASELINE' is the published cell."""
    by = {}
    for f in sorted(glob.glob(os.path.join(curvedir, "curve_*_attn2L_*.json"))):
        b = os.path.basename(f)
        if "matchedloss" in b or "oofep" in b:
            continue
        core = b[len("curve_"):-len(".json")]
        for h in ("_attn2L_logmse", "_attn2L_focal"):
            if h in core:
                name = core.split(h)[0]
                tag = core.split(h)[1].lstrip("_") or "BASELINE"
                break
        else:
            continue
        got = ep20(f)
        if got:
            by.setdefault(name, {})[tag] = (got[0], got[1], f)
    return by


def panel_a(fig, gs, by, names, fs):
    W = 5
    for k, name in enumerate(names):
        res = by[name]["BASELINE"][0]
        r, c = divmod(k, W)
        ax = fig.add_subplot(gs[r, c])
        ep = np.arange(1, res["epochs"] + 1)
        ax.plot(ep, mean_of(res, "train", "auroc"), "-", color=CB["vermil"], lw=1.1,
                label="train")
        ax.plot(ep, mean_of(res, "test", "auroc"), "-", color=C_ACCENT, lw=1.1,
                label="held-out test")
        ax.axvline(PUB_EPOCH, color=CB["grey"], lw=0.9, ls="--", zorder=1)
        ax.set_title(two_line(NICE.get(name, name)), fontsize=fs * 0.95, linespacing=1.12)
        if c == 0:
            ax.set_ylabel("AUROC", fontsize=fs)
        if r == 2 or k >= len(names) - W:
            ax.set_xlabel("epoch", fontsize=fs, labelpad=1.2)
        ax.tick_params(labelsize=fs * 0.9, pad=1.2, length=2)
        ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        if k == 0:
            ax.legend(loc="lower right", fontsize=fs * 0.88, frameon=False, borderpad=0.1,
                      handlelength=1.3, handletextpad=0.5, labelspacing=0.25)
    return W


def panel_b(ax, by, names, fs, rows):
    """strip plot of ep20 AUROC change against each construct's own published cell."""
    cells = [(t, lab, "lr") for t, lab in LR_CELLS] + [(t, lab, "bs") for t, lab in BS_CELLS]
    rng = np.random.default_rng(0)
    xt, xl, meds = [], [], []
    for i, (tag, lab, grp) in enumerate(cells):
        d = []
        for n in names:
            if tag not in by[n]:
                continue
            base = by[n]["BASELINE"][1]
            d.append((by[n][tag][1] - base, n))
        if not d:
            continue
        v = np.array([x for x, _ in d])
        j = rng.uniform(-0.16, 0.16, len(v))
        ax.plot(i + j, v, "o", mfc="none", mec=C_ACCENT, mew=0.8, ms=3.0, zorder=3,
                clip_on=True)
        m = float(np.median(v))
        ax.plot([i - 0.30, i + 0.30], [m, m], "-", color=CB["vermil"], lw=2.0, zorder=4,
                solid_capstyle="butt")
        meds.append((tag, m, len(v), v.min(), v.max()))
        xt.append(i); xl.append(lab)
        for dv, n in d:                       # record for the CSV and the stdout audit
            rows.append({"construct": n, "setting": tag, "group": grp,
                         "ref_batch_size": PUBCFG[n][0], "ref_lr": PUBCFG[n][1],
                         "ref_auroc": round(by[n]["BASELINE"][1], 4),
                         "auroc": round(by[n][tag][1], 4), "delta_auroc": round(dv, 4)})
    ax.axhline(0.0, color=CB["grey"], lw=1.0, zorder=1)
    ax.axvline(len(LR_CELLS) - 0.5, color="0.85", lw=0.8, zorder=0)
    ax.set_ylim(-0.04, 0.04)
    ax.set_xlim(-0.6, len(cells) - 0.4)
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, fontsize=fs)
    ax.set_yticks([-0.04, -0.02, 0.0, 0.02, 0.04])
    ax.tick_params(labelsize=fs * 0.9, pad=1.5, length=2)
    ax.set_ylabel("$\\Delta$ AUROC vs reference", fontsize=fs)
    yl = -0.0335
    ax.text((len(LR_CELLS) - 1) / 2, yl, "learning rate", fontsize=fs, ha="center",
            style="italic", color=CB["grey"])
    ax.text(len(LR_CELLS) + (len(BS_CELLS) - 1) / 2, yl, "batch size", fontsize=fs, ha="center",
            style="italic", color=CB["grey"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return meds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", default="curves")
    ap.add_argument("--figw", type=float, default=6.5)
    ap.add_argument("--figh", type=float, default=6.9)
    ap.add_argument("--fs", type=float, default=5.6)
    ap.add_argument("--dpi", type=int, default=600)
    ap.add_argument("--out", default="FIGURE_S3_optimization.pdf")
    ap.add_argument("--csv", default="hp_sweep_112_runs.csv")
    a = ap.parse_args()

    by = load(a.curves)
    names = [n for n in ORDER if n in by and "BASELINE" in by[n]]
    print(f"{len(names)} constructs with a baseline curve")

    set_style()
    fig = plt.figure(figsize=(a.figw, a.figh))
    outer = fig.add_gridspec(2, 1, height_ratios=[3.0, 1.15], hspace=0.30,
                             left=0.085, right=0.985, top=0.965, bottom=0.075)
    gsa = outer[0].subgridspec(3, 5, hspace=0.75, wspace=0.42)
    panel_a(fig, gsa, by, names, a.fs)
    axb = fig.add_subplot(outer[1])
    rows = []
    meds = panel_b(axb, by, names, a.fs, rows)

    fig.text(0.004, 0.988, "A", fontsize=a.fs * 1.9, fontweight="bold", va="top")
    fig.text(0.004, 0.252, "B", fontsize=a.fs * 1.9, fontweight="bold", va="top")

    out = os.path.join(FIGDIR, a.out)
    fig.savefig(out, dpi=a.dpi)
    print(f"WROTE {out}")

    cp = os.path.join(FIGDIR, a.csv)
    with open(cp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["construct", "setting", "group", "ref_batch_size",
                                           "ref_lr", "ref_auroc", "auroc", "delta_auroc"])
        w.writeheader()
        for r in sorted(rows, key=lambda r: (ORDER.index(r["construct"]), r["group"],
                                             r["setting"])):
            w.writerow(r)
    print(f"WROTE {cp}  ({len(rows)} runs)")

    print("\ncolumn medians (n, min, max):")
    for tag, m, n, lo, hi in meds:
        print(f"  {tag:>8s}  median {m:+.4f}  n={n:2d}  [{lo:+.4f}, {hi:+.4f}]")
    allv = np.array([r["delta_auroc"] for r in rows])
    print(f"\nall {len(allv)} runs: median {np.median(allv):+.4f}, "
          f"|delta|<=0.01 in {int((np.abs(allv) <= 0.01).sum())}/{len(allv)}, "
          f"range [{allv.min():+.4f}, {allv.max():+.4f}]")
    per = {n: [r["delta_auroc"] for r in rows if r["construct"] == n] for n in names}
    sp = {n: max(v + [0.0]) - min(v + [0.0]) for n, v in per.items()}
    print(f"per-construct spread incl. reference: median {np.median(list(sp.values())):.4f}, "
          f"max {max(sp.values()):.4f} ({max(sp, key=sp.get)})")


if __name__ == "__main__":
    main()
