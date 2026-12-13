"""build_motif_figure.py -- supplementary motif-recovery figure from m11_motif_recovery.json.

Three panels (CBE/APOBEC, ABE/TadA, ADAR): log2 base-enrichment of the panel top sites vs a matched
background at the two diagnostic flanking positions (-1, +1) around the edited base. Shows the ranking
recovers the canonical deaminase motifs (APOBEC 5'-U/AC, TadA 5'-U, ADAR 5'-G depletion + 3'-G enrichment).
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
M11 = os.path.join(os.environ.get("BERNAMAP_FIGURE_DATA",
                                  os.path.join(HERE, "data")),
                   "m11_motif_recovery.json")
d = json.load(open(M11))
BASES = ["A", "C", "G", "U"]
COL = {"A": "#2c7fb8", "C": "#d95f0e", "G": "#31a354", "U": "#756bb1"}
# Each panel is ONE construct, not a pooled class: the readouts come from the universes named in
# m11_motif_recovery.EDITORS (BE3 PRJNA498063, ABEmax PRJNA565401, ADAR2DD-E488Q PRJNA1112529).
# The titles say so, because "APOBEC" over a single rat APOBEC1 construct invited the reader to
# take it for every APOBEC enzyme, which the APOBEC3A construct does not support.
PANELS = [("CBE", "BE3 (rat APOBEC1), 498063", "recovers 5$'$-A ($-1$), AC context"),
          ("ABE", "ABEmax (TadA), 565401", "recovers 5$'$-U ($-1$)"),
          ("ADAR", "ADAR2DD-E488Q (ADAR2), 1112529", "5$'$-G depletion, 3$'$-G enrichment")]
# note: matplotlib titles are plain text; keep them free of LaTeX font macros
CLIP = 4.0  # log2 axis clip; CBE non-A at -1 have ~0 frequency (off-scale)

fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0), sharey=True)
for ax, (ed, title, note) in zip(axes, PANELS):
    ro = d["editors"][ed]["readout"]
    positions = ["-1", "+1"]
    x = np.arange(len(positions)); w = 0.2
    for i, b in enumerate(BASES):
        vals = [np.clip(ro[p][b]["log2_enr"], -CLIP, CLIP) for p in positions]
        ax.bar(x + (i - 1.5) * w, vals, w, color=COL[b], label=b, edgecolor="none")
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([f"${p}$" for p in positions])
    ax.text(0.5, 1.20, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=9.5, weight="bold")
    ax.text(0.5, 1.05, note, transform=ax.transAxes, ha="center", va="bottom", fontsize=8, color="0.3")
    ax.set_xlabel("position relative to edited base")
    ax.set_ylim(-CLIP - 0.3, CLIP + 0.3)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("log$_2$ enrichment vs\nmatched background")
axes[0].legend(ncol=4, fontsize=8, loc="lower center", frameon=False,
               bbox_to_anchor=(1.7, -0.62))
fig.subplots_adjust(bottom=0.34, top=0.74, wspace=0.12)
out = os.path.join(os.environ.get("BERNAMAP_FIGURE_OUT",
                                 os.path.join(HERE, "out")), "figS_motif.pdf")
fig.savefig(out, bbox_inches="tight")
print("wrote", out)
