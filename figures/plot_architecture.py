"""plot_architecture.py -- schematic of the BE-RNAmap architecture (manuscript Fig).

Left: three input modalities on the 201-nt window centred on a candidate A/C. Middle: per-modality encoders
producing d=128 tokens (4 RNA-FM pools, 1 contact-CNN, 1 motif/loop), plus a learned CLS. Right: a 2-layer
cross-modal transformer (self-attention over the 7 tokens), CLS read, log-rate regression head for the
TadA and APOBEC constructs and a focal classification head for the three ADAR constructs; per-position
propensities aggregate to the coverage-weighted editing index. Writes manuscript/figures/fig_bernamap_arch.pdf.
"""
import os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
fig, ax = plt.subplots(figsize=(11, 6)); ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")

def box(x, y, w, h, text, fc, ec="#444", fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                linewidth=1.2, edgecolor=ec, facecolor=fc))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)

def arrow(x1, y1, x2, y2, style="-|>", color="#555", lw=1.3):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=13,
                                 linewidth=lw, color=color, shrinkA=2, shrinkB=2))

BLU, GRN, PUR, ORG, GRY = "#dbe9f6", "#dcefe0", "#ece0f2", "#fde8d4", "#eeeeee"
# ---- inputs (left) ----
box(1, 46, 20, 10, "RNA-FM window\n(pretrained LM, 201 nt,\n$\\pm$100 $\\to$ 640-d/token)", BLU, fs=8.5)
box(1, 27, 20, 10, "Predicted 2D structure\n(ViennaRNA contact\nmap, 51$\\times$51)", GRN, fs=8.5)
box(1, 8, 20, 10, "Local features\n(motif $\\pm$10 one-hot\n+ loop geometry, 93-d)", PUR, fs=8.5)
# ---- encoders (middle-left) ----
box(28, 46, 18, 10, "Mean | Max | Std |\nEdited-base pooling", BLU, fs=8.5)
box(28, 27, 18, 10, "Contact CNN\n$\\to$ 64-d", GRN, fs=8.5)
box(28, 8, 18, 10, "Linear", PUR, fs=8.5)
for y in (51, 32, 13): arrow(21, y, 28, y)
# ---- token stack ----
tx = 52
labels = [("RNA-FM mean", BLU), ("RNA-FM max", BLU), ("RNA-FM std", BLU), ("RNA-FM edited", BLU),
          ("contact", GRN), ("motif+loop", PUR), ("[CLS]", ORG)]
for i, (lab, c) in enumerate(labels):
    yy = 50 - i * 5.6
    box(tx, yy, 15, 4.6, lab + "  (128-d)", c, fs=7.5)
arrow(46, 51, tx, 52); arrow(46, 32, tx, 35.6); arrow(46, 13, tx, 30)
ax.text(tx + 7.5, 57.5, "7 tokens", ha="center", fontsize=8.5, style="italic")
# ---- transformer ----
box(72, 20, 16, 24, "Cross-modal\nTransformer\n\n2 layers\nself-attention\n(4 heads, $d$=128)\n+ FFN, pre-norm", GRY, fs=9, bold=True)
for i in range(7): arrow(67, 50 - i * 5.6 + 2.3, 72, 40 - i * 1.6)
# ---- read + head ----
box(90, 33, 9, 9, "CLS read $\\to$\nlog-rate head\n(ADAR: focal\nclassifier)", ORG, fs=6.8)
arrow(88, 32, 90, 37.5)
box(90, 14, 9, 11, "Per-position\npropensity\n$\\to$ editing-\nindex panel", "#e9f0d9", fs=8, bold=True)
arrow(94.5, 33, 94.5, 25)
ax.text(50, 60.4, "BE-RNAmap", ha="center", fontsize=13, fontweight="bold")
plt.tight_layout()
out = os.path.join(os.environ.get("BERNAMAP_FIGURE_OUT",
                                 os.path.join(HERE, "out")), "fig_bernamap_arch.pdf")
plt.savefig(out, bbox_inches="tight"); print("wrote", out)
