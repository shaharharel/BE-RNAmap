#!/usr/bin/env python
"""Fig 1 - guide-independent BE RNA off-targeting + the BE-RNAmap pipeline
(no data; pure matplotlib boxes/arrows).

Two rows, matched to Methods and the architecture figure (fig:arch):
  (top)  DATA PIPELINE: BE-treated RNA-seq (+ untreated control) -> STAR
         (uniquely mapped, MD/NM) -> CDS longest isoform (hg38, HEK293T) ->
         per-position pileup over all covered A/C (overlap-safe count_coverage,
         trim=0) -> coverage-weighted editing index (Sigma edited / Sigma cov)
         per gene/exon. Common-SNP / Alu masking was AUDITED but NOT applied to
         the scored universe (Methods).
  (bottom) MODEL = BE-RNAmap: three views of the local window per candidate
         A/C (pretrained RNA-FM embedding, predicted base-pair contact map,
         motif+loop features) -> 128-d modality tokens + CLS -> 2-layer
         self-attention transformer -> per-position editing propensity (log-rate
         head) -> RANK -> top-K% PANEL. No coverage / expression input.

This is the ACTUAL model (attention transformer over RNA-FM + contact + motif),
not the old gradient-boosted motif baseline; the schematic states the leak-free
property (score ranks only; never enters the index numerator/denominator).
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from figstyle import set_style, save, CB

C_DATA = CB["skyblue"]
C_RNAFM = "#dbe9f6"
C_STRUCT = "#dcefe0"
C_MOTIF = "#ece0f2"
C_ATTN = "#eeeeee"
C_OUT = CB["orange"]
C_PANEL = CB["purple"]


def box(ax, x, y, w, h, text, fc, ec="#444", fs=6.4, tc="black", lw=0.8, bold=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                       linewidth=lw, edgecolor=ec, facecolor=fc, alpha=0.95)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, wrap=True,
            fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, lw=1.0, color="#555"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1),
                 arrowstyle="-|>", mutation_scale=9, lw=lw, color=color,
                 shrinkA=0, shrinkB=0))


def main():
    set_style()
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")

    # ---------------- ROW 1: DATA PIPELINE ----------------
    ax.text(1, 59.5, "Data pipeline  (Levanon coverage-weighted editing index)",
            fontsize=7.5, fontweight="bold", color=CB["blue"])
    y1, h = 47, 9
    steps = [
        (1,   "BE-treated\nRNA-seq\n(+ untreated\ncontrol)"),
        (16,  "STAR\nuniquely\nmapped\n(MD/NM)"),
        (30,  "CDS, longest\nisoform\n(hg38,\nHEK293T)"),
        (45,  "per-position\npileup\nall covered A/C\n(overlap-safe,\ntrim = 0)"),
        (63,  "coverage-weighted\nediting index\n$100\\cdot\\frac{\\Sigma\\,\\mathrm{edited}}{\\Sigma\\,\\mathrm{cov}}$\nper gene / exon"),
    ]
    ws = [13, 11, 13, 15, 20]
    xc = []
    for (x, txt), w in zip(steps, ws):
        box(ax, x, y1, w, h, txt, C_DATA, fs=5.7)
        xc.append((x, x + w))
    for i in range(len(steps) - 1):
        arrow(ax, xc[i][1], y1 + h / 2, xc[i + 1][0], y1 + h / 2, color=CB["blue"])

    ax.text(23, y1 - 2.3,
            "A$\\rightarrow$G (ABE) / C$\\rightarrow$T (CBE) / A$\\rightarrow$I (ADAR);  "
            "common-SNP and Alu masking audited but NOT applied to the scored universe",
            fontsize=5.0, ha="left", color=CB["grey"])

    # ---------------- ROW 2: MODEL (BE-RNAmap) ----------------
    ax.text(1, 37.5, "BE-RNAmap  (sequence + predicted structure; attention; leak-free)",
            fontsize=7.5, fontweight="bold", color=CB["blue"])

    # three input views (stacked, left)
    y_top, hh = 30.5, 5.4
    box(ax, 1, y_top, 21, hh,
        "RNA-FM embedding\n(pretrained LM, 640-d, 4 pools)", C_RNAFM, fs=5.6)
    box(ax, 1, y_top - 7.2, 21, hh,
        "predicted contact map\n(ViennaRNA base-pairs)", C_STRUCT, fs=5.6)
    box(ax, 1, y_top - 14.4, 21, hh,
        "motif $\\pm$10 one-hot\n+ loop geometry (93-d)", C_MOTIF, fs=5.6)
    ax.text(11.5, y_top - 16.9, "per candidate A/C window; no coverage / expression",
            fontsize=5.0, ha="center", color=CB["grey"])

    # -> modality tokens
    ytok = y_top - 7.2 + hh / 2
    box(ax, 30, y_top - 8.0, 15, 20.5,
        "six 128-d\nmodality tokens\n+ [CLS]", C_ATTN, fs=6.0)
    for yv in (y_top + hh / 2, y_top - 7.2 + hh / 2, y_top - 14.4 + hh / 2):
        arrow(ax, 22, yv, 30, ytok, color="#777")

    # -> transformer
    box(ax, 51, y_top - 8.0, 18, 20.5,
        "self-attention\ntransformer\n\n2 layers\n(4 heads, $d$=128)", C_ATTN, fs=6.2,
        bold=True, ec="#333", lw=1.0)
    arrow(ax, 45, ytok, 51, ytok, color="#555")

    # -> per-position propensity
    box(ax, 75, y_top - 4.0, 15, 12.5,
        "per-position\nediting\npropensity\n(log-rate head)", C_OUT, fs=5.9)
    arrow(ax, 69, ytok, 75, ytok, color="#555")

    # -> RANK -> panel (below)
    box(ax, 75, y_top - 20.0, 23, 10.5,
        "RANK all sites\n$\\rightarrow$ top-$K$% PANEL\n(targeted RNA-seq\npre-screen; gene / exon\nhotspot deliverable)",
        C_PANEL, tc="white", fs=5.8)
    arrow(ax, 82.5, y_top - 4.0, 82.5, y_top - 9.5, color=C_PANEL)

    # leak-free note (no em-dash)
    ax.text(50, 4.4,
            "The model score RANKS and SELECTS sites only; it never enters the "
            "numerator or denominator of any reported editing index.",
            fontsize=6.0, ha="center", style="italic", color="black")

    fig.tight_layout()
    save(fig, "fig1_schematic.pdf")


if __name__ == "__main__":
    main()
