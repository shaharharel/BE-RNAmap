"""Shared publication style for the manuscript figures (Genome Research aesthetic).

Colorblind-safe palette (Wong 2011 / Okabe-Ito), Helvetica-like sans, ~7 pt labels,
tight layout, no chartjunk. Imported by every fig*.py generator.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- paths -----------------------------------------------------------------
# The producers read aggregated results and write PDFs. Neither the inputs nor the
# outputs are in this repository, so both directories are set from the environment:
#   BERNAMAP_FIGURE_DATA   where the aggregated inputs are read from
#   BERNAMAP_FIGURE_OUT    where the PDFs are written
# Each defaults to a directory beside this file, which is created on demand.
HERE = os.path.dirname(os.path.abspath(__file__))
DATADIR = os.environ.get("BERNAMAP_FIGURE_DATA", os.path.join(HERE, "data"))
FIGDIR = os.environ.get("BERNAMAP_FIGURE_OUT", os.path.join(HERE, "out"))
CACHE = os.path.join(FIGDIR, ".cache")
os.makedirs(FIGDIR, exist_ok=True)
os.makedirs(CACHE, exist_ok=True)

# --- colorblind-safe palette (Okabe-Ito) -----------------------------------
CB = {
    "black":   "#000000",
    "orange":  "#E69F00",
    "skyblue": "#56B4E9",
    "green":   "#009E73",
    "yellow":  "#F0E442",
    "blue":    "#0072B2",
    "vermil":  "#D55E00",
    "purple":  "#CC79A7",
    "grey":    "#999999",
}
# semantic roles used across figures
C_MODEL = CB["blue"]
C_COV   = CB["orange"]
C_RAND  = CB["grey"]
C_CTRL  = CB["green"]
C_ABE   = CB["blue"]
C_CBE   = CB["vermil"]

# --- Levanon house style (per-editor / control-vs-editor) -------------------
# control = calm blue, editor = warm red (Buchumenski/Eidelman dot-plot aesthetic)
C_CONTROL = "#5B8FB9"
C_EDITOR  = "#C0392B"
# per-deaminase-class: TadA (ABE) red, APOBEC (CBE) teal, ADAR purple
C_TADA   = "#C0392B"   # engineered TadA / ABE
C_APOBEC = "#17A398"   # APOBEC1 / CBE (teal)
C_ADAR   = "#8E44AD"   # ADAR / A-to-I (purple)
CLASS = {"ABE": C_TADA, "CBE": C_APOBEC, "ADAR": C_ADAR}
# graded grays for ranked baselines (weak -> strong), BE-RNAmap = accent
GRAYS = ["#cfcfcf", "#a6a6a6", "#7d7d7d", "#565656"]
C_ACCENT = "#1F6FB2"   # saturated blue for the full model


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 8,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "lines.linewidth": 1.2,
        "pdf.fonttype": 42,       # editable text in Illustrator
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def panel_label(ax, s, dx=-0.14, dy=1.06):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="top", ha="left")


def save(fig, name, dpi=600):
    # dpi applies only to rasterised artists. Everything in these figures is vector except the
    # imshow heatmaps, and those were being written at matplotlib's default 100 dpi, which put
    # fig5_hotspot_panel's 947 gene rows into 471 device pixels: with interpolation="nearest" that
    # drops roughly every other row rather than blending them, so the figure could not show the row
    # set its own caption describes. 600 dpi gives about 3 px per row and meets the journal's raster
    # requirement. Vector figures are byte-identical either way.
    out = os.path.join(FIGDIR, name)
    fig.savefig(out, dpi=dpi)
    sz = os.path.getsize(out)
    print(f"WROTE {out}  ({sz/1024:.1f} kB)")
    return out
