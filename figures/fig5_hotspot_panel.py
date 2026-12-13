#!/usr/bin/env python
"""fig:deliverable, panel A alone, at the size a standalone manuscript figure allows.

This is the gene x construct heatmap of fig_deliverable_constructs.py and nothing
else. The data path, the gene universe, the row set and the clustering are imported
from that script rather than reimplemented, so the two cannot drift apart; only the
canvas changes. Everything the companion panels would have carried belongs in the
caption, not on the figure.

Rows are the predicted hotspot panel: the union over the sixteen constructs of each
construct's top-1% genes by predicted editing index, over the genes covered at
>= 20 target bases in EVERY construct. Colour is the gene's within-construct
percentile, so a column says which genes a construct prefers and not how active it
is, the observed genome-wide index spanning 44-fold across these columns.
"""
import matplotlib.pyplot as plt
from figstyle import set_style, save, FIGDIR, HERE
import os

import fig_deliverable_constructs as F


def main():
    M, NS, CV, OB = F.load()
    common = list(M.index)
    PCT = M.rank(pct=True) * 100.0
    called, measured = F.gold_sets()

    k = int(round(len(common) * F.TOPK))
    tops = {c: set(M[c].nlargest(k).index) for c in F.NAMES}
    rows = sorted(set.union(*tops.values()))
    print(f"[data] {len(common)} genes covered at >= {F.MIN_SITES} target bases in all "
          f"{F.N} constructs; rows = union of top-{F.TOPK:.0%} ({k} genes each) "
          f"= {len(rows)}")

    set_style()
    # The heatmap keeps a CONSTANT height per row, so the figure grows with the panel
    # instead of the rows being squeezed. The reference is the pre-exclusion build:
    # 637 rows in a 3.96 in tall axes, i.e. 0.00622 in per row. panel_A's three stack
    # offsets are fractions of the axes height, so they are rescaled by the same factor
    # to keep the furniture above the heatmap at a fixed absolute size.
    ROW_IN = 0.80 * 3.96 / 637.0     # inches per row; 80% of the reference row height
    BELOW, ABOVE = 1.089, 0.760      # inches of furniture under and over the heatmap
    W = 7.1                          # full text width, the heatmap takes most of it
    h_ax = ROW_IN * len(rows)
    H = h_ax + BELOW + ABOVE
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.200, BELOW / H, 0.672, h_ax / H])
    genes, blocks = F.panel_A(ax, fig, PCT, rows, called,
                              base_bar=False, cbar="right")
    print(f"[layout] {len(rows)} rows -> figure {W:.2f} x {H:.2f} in "
          f"(heatmap axes {h_ax:.2f} in tall)")

    print("\n[row blocks] mean within-construct percentile by family")
    for s_, e_, lab, fm in blocks:
        print(f"    {lab:20s} n={e_ - s_:4d}   "
              + "  ".join(f"{f} {v:4.1f}" for f, v in fm.items()))

    save(fig, "fig5_hotspot_panel.pdf")
    fig.savefig(os.path.join(FIGDIR, "fig5_hotspot_panel.png"), dpi=200)


if __name__ == "__main__":
    main()
