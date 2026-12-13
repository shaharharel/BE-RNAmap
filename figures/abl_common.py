"""Shared pieces for the ablation figure candidates (fig_abl_opt*.py).

The arm is named ``deaminaformer`` wherever a stored artifact is indexed. That was
the model's name while the results were produced, and the key is part of the data
files, so renaming it here would stop the figures from reading their inputs. The
printed labels say BE-RNAmap.

Everything here is layout agnostic: the accessors come from fig_ablation_main (same rows,
same artifacts), and this module adds only the things every candidate needs to agree on.

  FAMCOL      deaminase family colours. House semantics kept (TadA warm, APOBEC teal, ADAR
              purple) but the within-family pairs are separated by lightness, because the
              previous ADAR1 / ADAR2 pair was indistinguishable in print and in deuteranopia.
  PAIRED      paired gene-block bootstrap, BE-RNAmap minus motif, on enr@0.1%, for all
              fourteen constructs (ci_enr01_all11.json plus ci_adar.json).
  holm()      Holm over the family of fourteen, alpha 0.05. Verdict per construct:
              'df', 'motif' or 'ns'. Recomputed here rather than transcribed, because
              ABLATION_NOTES.md says the table must not be treated as final.
  TIE_*       the two tie devices used in the figures, both declared rather than inferred:
              a +/-5% ratio band on enrichment (a reading aid, not a test) and a 0.005
              AUROC / 0.01 Spearman tolerance, which is the scale on which these arms are
              reproducible across retrains.
"""
import json
import os
import numpy as np

from fig_ablation_main import (enr_at, point, best_base, INFO, KEYS, BASE, DEPTHS,  # noqa: F401
                               ALAB, M, KP, AD, CV)
from figstyle import DATADIR, GRAYS, C_ACCENT, CB

FAMORDER = ["TadA", "rAPOBEC1", "APOBEC3A", "ADAR2", "ADAR1"]
FAMCOL = {
    "TadA":      "#C0392B",   # engineered TadA, house red
    "rAPOBEC1":  "#17A398",   # APOBEC family, house teal
    "APOBEC3A":  "#0B5D55",   # same family, darker
    "ADAR2":     "#A569BD",   # ADAR family, house purple
    "ADAR1":     "#5B2C83",   # same family, darker
}
ARM_MARK = {"kmer": "v", "pwm": "^", "motif": "s", "rnafm": "D", "deaminaformer": "o"}
ARM_COL = {"kmer": GRAYS[0], "pwm": GRAYS[1], "motif": GRAYS[3], "rnafm": "#8C8C8C",
           "deaminaformer": C_ACCENT}
C_BEHIND = "#D1495B"
C_TIE = "#BFBFBF"

TIE_RATIO = 0.05        # enrichment ratios inside +/-5% are drawn as ties
TIE_AUROC = 0.005       # AUROC differences below this are drawn as ties
TIE_SPEAR = 0.01

HEADLINE_K = 0.1        # the depth the manuscript reports
SHOWN_DEPTHS = [0.1, 0.5, 1.0, 5.0]

_CI = json.load(open(os.path.join(DATADIR, "ci_enr01_all11.json")))
_CA = json.load(open(os.path.join(DATADIR, "ci_adar.json")))
PFLOOR = 1.0 / 2000     # B = 2000, so a reported 0.0 means "at or below 1/B"

PAIRED = {}
for _src in (_CI, _CA):
    for _k, _v in _src.items():
        _d = _v["paired"]["deaminaformer_minus_motif"]
        PAIRED[_k] = {"diff": _d["point_diff"], "ci": tuple(_d["ci95"]),
                      "p": max(_d["two_sided_p"], PFLOOR)}


def holm(alpha=0.05, family=None):
    """Holm step-down over the paired tests. Returns construct -> 'df' / 'motif' / 'ns'."""
    keys = list(family or PAIRED)
    m = len(keys)
    order = sorted(keys, key=lambda k: PAIRED[k]["p"])
    out = {k: "ns" for k in keys}
    for i, k in enumerate(order):
        if PAIRED[k]["p"] <= alpha / (m - i):
            out[k] = "df" if PAIRED[k]["diff"] > 0 else "motif"
        else:
            break                      # step-down: the first failure stops the chain
    return out


HOLM = holm()


def ratio(k, K=HEADLINE_K, arm="deaminaformer"):
    """arm enrichment divided by the best single-modality arm, at depth K."""
    b, _ = best_base(k, lambda kk, a: enr_at(kk, a, K))
    return enr_at(k, arm, K) / b


def shortfall(k, arm, K=HEADLINE_K):
    """how many fold BELOW the best arm of all five this arm falls (1.0 = it is the best)."""
    vals = [enr_at(k, a, K) for a in BASE + ["deaminaformer"]]
    vals = [v for v in vals if np.isfinite(v)]
    return max(vals) / enr_at(k, arm, K)


def tally(getter, keys=None):
    """how many constructs BE-RNAmap leads on, and the names of the ones it does not."""
    keys = keys or KEYS
    lost = []
    n = 0
    for k in keys:
        d = getter(k, "deaminaformer")
        b, _ = best_base(k, getter)
        if not (np.isfinite(d) and np.isfinite(b)):
            continue
        if d > b:
            n += 1
        else:
            lost.append(k)
    return n, lost


def fam_legend_handles(Line2D, lw=1.4):
    return [Line2D([0], [0], color=FAMCOL[f], lw=lw, label=f) for f in FAMORDER]


# ---------------------------------------------------------------------------------------
# Additions for the second round of candidates (fig_abl_opt7/8/9).
#
# EQUIVALENCE BAND. Declared once and applied SYMMETRICALLY: an arm inside the band of the
# row's best arm is drawn hollow and counted as tied-best, and that includes BE-RNAmap,
# so the device demotes our own narrow wins as readily as it rescues a narrow loss. The two
# widths are measurement facts, not conveniences: 0.002 is the full observed AUROC range over
# three refits of the same model, and 8% is the worst measured retrain coefficient of
# variation on enr@0.1% (sd 1.413 on a mean of 17.711, ABEmax 660112, ABLATION_NOTES.md).
BAND_ENR = 0.08         # relative, on enrichment
BAND_AUROC = 0.002      # absolute, on AUROC
EPS = 1e-9              # a cell exactly ON the boundary counts as tied, not as a loss

# Retrain intervals. Only three constructs were ever reseeded; the numbers are the seed mean
# and sd from ABLATION_NOTES.md ("Retrain-aware intervals"), carried here rather than recomputed
# because the individual fits live in data/tailtrain/ and data/depth_*.json.
RETRAIN = {
    ("ABEmax_660112", "deaminaformer"):      (17.711, 1.413, 3),
    ("PRJNA565401_ABEmax", "deaminaformer"): (31.342, 0.564, 3),
    ("E59A-V106W_660634", "motif"):          (11.082, 0.444, 4),
}

# Panel C of the scientist's spec, as supplied. These reproduce exactly from
# shortfall() over the eleven constructs that carry all five arms.
SHORTFALL = {"deaminaformer": (1.04, 1.24), "motif": (1.17, 1.69), "rnafm": (1.51, 2.17),
             "kmer": (2.27, 4.40), "pwm": (2.30, 4.83)}

GLOBAL_INDEX = {k: v["global_index"] for src in (_CI, _CA) for k, v in src.items()}
FRAC_DF_WINS = {k: v["paired"]["deaminaformer_minus_motif"]["frac_reps_arm_wins"]
                for src in (_CI, _CA) for k, v in src.items()}


def row_best(k, getter):
    """the best value over ALL five arms on this construct, and which arm it was."""
    v = {a: getter(k, a) for a in BASE + ["deaminaformer"]}
    v = {a: x for a, x in v.items() if np.isfinite(x)}
    a = max(v, key=v.get)
    return v[a], a


def state(k, arm, getter, band, relative):
    """'best', 'tied' or 'behind' for one arm on one construct, under the equivalence band.

    Symmetric by construction: the comparison is against the row's best arm, so an arm that
    IS the best but only inside the band of the runner-up is returned as 'tied' too.
    """
    v = getter(k, arm)
    best, _ = row_best(k, getter)
    others = [getter(k, a) for a in BASE + ["deaminaformer"] if a != arm]
    others = [x for x in others if np.isfinite(x)]
    runner = max(others)
    if relative:
        inside = v / best >= 1 - band - EPS
        lead = v / runner - 1
    else:
        inside = v - best >= -band - EPS
        lead = v - runner
    if not inside:
        return "behind"
    return "best" if lead > band + EPS else "tied"


def verdict4(k):
    """four-state Holm glyph: 'df', 'motif', 'df_dir', 'motif_dir' or 'ns'.

    The two directional states are for cells the correction leaves unresolved although the
    bootstrap is far from centred: the interval crosses zero, but one arm wins in at least
    90% of the replicates. REPAIR (0.943) and RtABE (0.923) are the cases the spec names.
    """
    v = HOLM[k]
    if v != "ns":
        return v
    f = FRAC_DF_WINS[k]
    if f >= 0.90:
        return "df_dir"
    if f <= 0.10:
        return "motif_dir"
    return "ns"


def fam_rows(sort_key=None):
    """constructs grouped by family, sorted inside each family by BE-RNAmap margin at 1%.

    Returns the ordered keys and, per family, the (first, last) index of its block, which is
    what the left gutter bracket is drawn from.
    """
    if sort_key is None:
        def sort_key(k):
            # margin over the best COMPETING arm, not over the row best: at 1% BE-RNAmap
            # IS the row best on 13 of 14, so a ratio to the row best would sort nothing
            return -(enr_at(k, "deaminaformer", 1.0) /
                     best_base(k, lambda kk, a: enr_at(kk, a, 1.0))[0])
    keys, blocks = [], {}
    for f in FAMORDER:
        ks = sorted([k for k in KEYS if INFO[k][1] == f], key=sort_key)
        blocks[f] = (len(keys), len(keys) + len(ks) - 1)
        keys += ks
    return keys, blocks
