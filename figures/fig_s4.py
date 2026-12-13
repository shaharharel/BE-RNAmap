#!/usr/bin/env python
"""fig_s4.py -- Figure S4: held-out AUROC in the least- and most-similar test-gene quintiles.

One row per construct, two dots joined by a line: the open dot is Q1 (the test genes least similar
to anything their fold trained on), the filled dot is Q5 (the most similar). The axis is fixed from
0.5 to 1.0 with a dashed line at 0.5, so the distance from chance and the size of the similarity
effect are read off the same scale. That is the whole point of the layout: a heatmap or a bar chart
shows the difference but hides how far above chance both ends sit.

AUROC is the COVERAGE-DECILE-MATCHED value, not the raw one, because coverage is the obvious
confounder: deeper genes are both easier and more likely to resemble a training gene. The matched
value is the mean over coverage deciles within the bin, and the coverage-only AUROC in the same
cells sits at 0.49 to 0.52 everywhere, which is the floor these numbers have to be read against.

Panel A is the RNA-FM embedding measure, panel B the direct canonical 13-mer containment measure.
A is the model's own representation (its first 640-d input block), so binning on it partly bins on
a feature the model consumes. B is raw sequence and shares nothing with the model, which is why the
two panels answer different questions and are shown side by side rather than averaged.
"""
import argparse, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import set_style, C_ACCENT, CB

FIGDIR = os.environ.get("BERNAMAP_FIGURE_OUT",
                        os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))

NICE = {"PRJNA565401_ABEmax": "ABEmax (PRJNA565401)", "ABEmax_660112": "ABEmax (PRJNA660112)",
        "miniABEmax-V82G_565401": "miniABEmax-V82G (PRJNA565401)",
        "E59A-V106W_660634": "ABEmax-E59A/V106W (PRJNA660634)",
        "PRJNA811343_ABE8e": "ABE8e (PRJNA811343)", "ABE8e_1086170": "ABE8e (PRJNA1086170)",
        "PRJNA811343_ABE9": "ABE9 (PRJNA811343)", "PRJNA811343_ABE9.1": "ABE9.1 (PRJNA811343)",
        "PRJNA498063": "BE3 (PRJNA498063)", "BE4max_660112": "BE4max (PRJNA660112)",
        "BE4max-A3A_660112": "BE4max-A3A (PRJNA660112)", "REPAIR": "REPAIRv1 (PRJNA414340)",
        "RECODE": "MCP-ADAR1dd (PRJNA1393754)", "PRJNA1112529": "ADAR2DD-E488Q (PRJNA1112529)"}

GROUPS = [("Adenine base editors (TadA)",
           ["PRJNA565401_ABEmax", "ABEmax_660112", "miniABEmax-V82G_565401", "E59A-V106W_660634",
            "PRJNA811343_ABE8e", "ABE8e_1086170", "PRJNA811343_ABE9", "PRJNA811343_ABE9.1"]),
          ("Cytosine base editors (APOBEC)",
           ["PRJNA498063", "BE4max_660112", "BE4max-A3A_660112"]),
          ("ADAR-based RNA editors", ["REPAIR", "RECODE", "PRJNA1112529"])]


def load(path, key="auroc_covmatched"):
    """construct -> (Q1, Q5) on the coverage-matched AUROC, falling back to the raw one."""
    out = {}
    for r in json.load(open(path)):
        if r.get("status") not in (None, "OK") or not r.get("bins"):
            continue
        b = r["bins"]
        q1 = b[0].get(key) or b[0].get("auroc")
        q5 = b[-1].get(key) or b[-1].get("auroc")
        out[r["construct"]] = (float(q1), float(q5))
    return out


def panel(ax, data, title, fs):
    y, labs, deltas = [], [], []
    row = 0
    for gname, members in GROUPS:
        present = [m for m in members if m in data]
        if not present:
            continue
        row += 1                                        # a blank slot for the group header
        ax.text(0.503, -row, gname, fontsize=fs * 0.95, style="italic", va="center",
                color=CB["grey"])
        for m in present:
            row += 1
            q1, q5 = data[m]
            deltas.append(q5 - q1)
            ax.plot([q1, q5], [-row, -row], "-", color=C_ACCENT, lw=1.3, zorder=2,
                    solid_capstyle="round")
            ax.plot([q1], [-row], "o", mfc="white", mec=C_ACCENT, mew=1.3, ms=4.6, zorder=3)
            ax.plot([q5], [-row], "o", mfc=C_ACCENT, mec=C_ACCENT, ms=4.6, zorder=3)
            y.append(-row); labs.append(NICE.get(m, m))
    ax.axvline(0.5, color=CB["grey"], lw=1.0, ls="--", zorder=1)
    for g in (0.6, 0.7, 0.8, 0.9, 1.0):
        ax.axvline(g, color="0.90", lw=0.6, zorder=0)
    ax.set_xlim(0.5, 1.0)
    ax.set_ylim(-row - 0.8, -0.2)
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=fs)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.tick_params(labelsize=fs, length=2, pad=1.5)
    ax.set_xlabel("held-out AUROC (coverage-matched)", fontsize=fs)
    med = float(np.median(deltas))
    ax.set_title(f"{title}\nmedian Q5 $-$ Q1 = {med:+.3f} AUROC", fontsize=fs * 1.05)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    return med, deltas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rnafm", default="nn_rnafm_14.json")
    ap.add_argument("--kmer", default=None, help="13-mer json, same bin schema")
    ap.add_argument("--figw", type=float, default=7.0)
    ap.add_argument("--figh", type=float, default=4.5)
    ap.add_argument("--fs", type=float, default=6.2)
    ap.add_argument("--dpi", type=int, default=600)
    ap.add_argument("--out", default="FIGURE_S4_similarity.pdf")
    a = ap.parse_args()

    set_style()
    A = load(a.rnafm)
    B = load(a.kmer) if a.kmer and os.path.exists(a.kmer) else None
    n = 2 if B else 1
    fig, axes = plt.subplots(1, n, figsize=(a.figw, a.figh), squeeze=False,
                             gridspec_kw={"wspace": 0.55 if n == 2 else 0.1})
    mA, dA = panel(axes[0, 0], A, "A   RNA-FM embedding similarity", a.fs)
    print(f"A: {len(dA)} constructs, median {mA:+.4f}, "
          f"Q5>Q1 in {sum(d > 0 for d in dA)}/{len(dA)}")
    if B:
        mB, dB = panel(axes[0, 1], B, "B   Direct 13-mer containment", a.fs)
        print(f"B: {len(dB)} constructs, median {mB:+.4f}, "
              f"Q5>Q1 in {sum(d > 0 for d in dB)}/{len(dB)}")
    h = [plt.Line2D([], [], marker="o", ls="none", mfc="white", mec=C_ACCENT, mew=1.3, ms=4.6),
         plt.Line2D([], [], marker="o", ls="none", mfc=C_ACCENT, mec=C_ACCENT, ms=4.6)]
    fig.legend(h, ["Q1: least similar test genes", "Q5: most similar test genes"],
               loc="lower center", ncol=2, fontsize=a.fs, frameon=False,
               bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    out = os.path.join(FIGDIR, a.out)
    fig.savefig(out, dpi=a.dpi)
    print(f"WROTE {out}")


if __name__ == "__main__":
    main()
