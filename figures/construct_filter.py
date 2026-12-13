"""The construct-level data-quality exclusion, defined ONCE for every figure.

THE RULES. A construct enters the manuscript's figures only if it passes BOTH of two
data-quality tests. Neither looks at how well anything predicts: the first is about how much
data there is, the second about whether the experiment edited anything. Both are applied before
any result is read, they are the only exclusions any figure applies, and each is one number
below. To see which constructs they remove, run this file.

  1. MIN_COVERED_POSITIONS. The model must be fit on a universe of at least this many covered
     target bases.
  2. MIN_PANEL_SIGNAL_RATIO. At the construct's own top-0.1% predicted panel, the TREATED arm's
     editing index must exceed the matched CONTROL arm's index over those same positions by at
     least this factor. A construct whose control arm is as concentrated at the panel as the
     treated arm has no editor-induced signal to model, whatever its index looks like
     genome-wide.

WHY A UNIVERSE THRESHOLD. A per-position model is only as good as the number of edited
positions it is fit on. A construct whose covered universe is a third of everybody else's
carries roughly a third of the positions and, at a comparable editing index, a small fraction
of the edited ones, so its out-of-fold model is the weakest in the corpus for a reason that has
nothing to do with its enzyme. Keeping it would put a measurement-quality artifact into
comparisons that are supposed to be about deaminases.

WHAT THEY CURRENTLY REMOVE, one construct each.

  Rule 1 removes ABE9 1086170: about 1.06M covered positions against 3.4M to 5.4M for the
  others, genome-wide index 0.138%, so roughly 64,000 edited positions. Nothing else is within
  a factor of three of the threshold, so its exact value does not matter: any cut between 1.1M
  and 3.3M removes this construct and no other.

  Rule 2 removes AncBE4max 660112. Genome-wide it reads 0.0758% treated against 0.0465%
  control, 1.63x, already weak; at its own top-0.1% panel the treated index is 0.335% against a
  control index of 0.229%, so the panel concentrates the treated arm 4.42-fold and the CONTROL
  arm 4.92-fold. The control is the better-enriched of the two, which is not a weak editor but
  an absent one: the panel is picking up something both arms share. Its own study and pipeline
  give BE4max 660112 6.14x genome-wide and 4.17 on this ratio, and no other construct in the
  corpus falls below 4.17, so again the exact threshold does not matter.

  A construct with no vendored control arm cannot be judged by rule 2 and passes it. Five do:
  ABEmax 565401, BE3 498063 and the three ADAR editors, all of them high-activity arms.

  BE3 PRJNA528561 is excluded on the same criterion but needs no code: it was screened out
  before the universes were built (treated 0.0826% against control 0.0628%, 1.3x, on/off 2.1x,
  the same top trinucleotide ACG in BOTH arms, and a pentanucleotide floor of 1.10x BELOW its
  trinucleotide floor of 2.13x), and it appears in no construct list and no vendored data file.

WHAT RULE 2 GIVES UP, STATED PLAINLY. The statistics above are computed over all covered
positions, and the manuscript's own supplementary note (iii) argues that this particular
comparison is dominated by homozygous and heterozygous variants of the shared HEK293T
background rather than by editing. Restricted to germline-free positions (untreated arm covered
at >= 10 with ZERO edited reads, both arms on one co-covered universe) every discriminating
readout for these two constructs reverses:

    treated over control        AncBE4max 1.63x -> 2.34x     BE3 528561 1.32x -> 1.64x
    top trinucleotide           ACG in both arms -> ACT in the treated arm of both, the
                                context every other rat and ancestral APOBEC1 editor selects
    pentanuc. vs trinuc. floor  inversion gone: 2.45x over 1.66x, and 3.89x over 2.02x
    off-channel null            flat at 0.98 to 1.04x either way

So rule 2 excludes these two on the RAW statistic, knowing the germline-free restatement points
the other way. That is a deliberate choice of the strict reading, not an oversight, and anyone
reconsidering it should start from note (iii) rather than from the numbers above. The
germline-free versions CANNOT be recomputed here: no vendored file carries per-position control
coverage or control edited counts, which that definition needs; ctrl_*.json and uni_*.json are
aggregates over K, and the vendored meta shards carry cov_t and rate_t but no control columns.
Settling it means pulling the per-position tables carrying cov_c and rate_c.

AGREEMENT WITH THE PAIR MATRICES. Both pred_panel_matrix.json and its rtabe_logmse counterpart
carry a `lowsignal` flag on 6 of their 144 rows. Rule 2 reproduces that flag exactly: the 6
flagged rows are precisely the 6 rows involving AncBE4max 660112, and no other row is flagged.
The flag is therefore redundant once this module is applied, and a script that still filters on
it is doing no additional work.

HOW THE UNIVERSE IS MEASURED. From the vendored pair matrix: each row carries `n`, the number
of positions covered in BOTH constructs of the pair, so the largest `n` over the pairs a
construct takes part in is a lower bound on its own covered universe and is what the rule uses.
This keeps the rule derived from vendored data rather than from a hand-copied table.

USAGE. Every figure script applies it at load time:

    from construct_filter import keep_construct, keep_pair, filter_rows, EXCLUDED
    rows = [r for r in rows if keep_pair(r["src_key"], r["tgt_key"])]
    names = [c for c in names if keep_construct(c)]

For files keyed by display strings rather than keys ("ABE9 1086170", "ABE9 811343 vs ABE9
1086170"), use `mentions_excluded(text)`.
"""
from __future__ import annotations

import glob
import json
import os
from functools import lru_cache

HERE = os.path.dirname(os.path.abspath(__file__))
DATADIR = os.environ.get("BERNAMAP_FIGURE_DATA", os.path.join(HERE, "data"))
PAIR_MATRIX = os.path.join(DATADIR, "pred_panel_matrix.json")

#: rule 1. A construct needs this many covered target bases in its universe.
MIN_COVERED_POSITIONS = 2_000_000

#: rule 2. At the construct's own top-0.1% panel, treated enrichment / control enrichment.
#: At or below 1 the control arm is the better-enriched of the two, so there is no
#: editor-induced signal for a model to learn.
MIN_PANEL_SIGNAL_RATIO = 1.0

#: rule 2 is evaluated at this panel size, the one the figures deliver
SIGNAL_PANEL_K = 0.1

#: display spellings that no key-to-label rule derives (none needed so far)
EXTRA_ALIASES: dict[str, set[str]] = {}


@lru_cache(maxsize=1)
def universe_sizes() -> dict[str, int]:
    """Lower bound on each construct's covered universe, from the vendored pair matrix."""
    out: dict[str, int] = {}
    for r in json.load(open(PAIR_MATRIX)):
        for k in (r["src_key"], r["tgt_key"]):
            out[k] = max(out.get(k, 0), int(r["n"]))
    return out


@lru_cache(maxsize=1)
def panel_signal() -> dict[str, float]:
    """Treated-over-control enrichment at each construct's own top-0.1% panel.

    Read from the vendored control panels (data/phase4_panels/ctrl_<key>.json), which carry the
    treated and control index over the same positions. A construct with no control file is
    absent from this mapping and passes rule 2 by default.
    """
    out: dict[str, float] = {}
    for p in glob.glob(os.path.join(DATADIR, "phase4_panels", "ctrl_*.json")):
        d = json.load(open(p))
        row = next((r for r in d["rows"] if r["K"] == SIGNAL_PANEL_K), None)
        if row and row.get("enr_c"):
            out[d["universe"]] = row["enr_t"] / row["enr_c"]
    return out


@lru_cache(maxsize=1)
def excluded() -> frozenset[str]:
    """Construct keys failing either rule."""
    thin = {k for k, n in universe_sizes().items() if n < MIN_COVERED_POSITIONS}
    nosig = {k for k, r in panel_signal().items() if r <= MIN_PANEL_SIGNAL_RATIO}
    return frozenset(thin | nosig)


@lru_cache(maxsize=1)
def aliases() -> frozenset[str]:
    """Every spelling of an excluded construct: its key and its display form."""
    out: set[str] = set()
    for k in excluded():
        out.add(k)
        out.add(k.replace("_", " "))
        out |= EXTRA_ALIASES.get(k, set())
    return frozenset(out)


def keep_construct(key: str) -> bool:
    return key not in excluded() and key.replace("_", " ") not in aliases()


def keep_pair(a: str, b: str) -> bool:
    return keep_construct(a) and keep_construct(b)


def mentions_excluded(text: str) -> bool:
    """True if any spelling of an excluded construct appears in a free-text label."""
    return any(a in text for a in aliases())


def filter_rows(rows, *keys, text_keys=()):
    """Drop dict rows that involve an excluded construct.

    `keys` are fields holding construct keys; `text_keys` are fields holding free text
    (a pair label, a display name) that is searched for any excluded spelling.
    """
    out = []
    for r in rows:
        if any(not keep_construct(str(r[k])) for k in keys if k in r):
            continue
        if any(mentions_excluded(str(r[k])) for k in text_keys if k in r):
            continue
        out.append(r)
    return out


#: resolved once, for scripts that want the set directly
EXCLUDED = excluded()


if __name__ == "__main__":
    sig = panel_signal()
    print(f"rule 1  MIN_COVERED_POSITIONS  = {MIN_COVERED_POSITIONS:,}")
    print(f"rule 2  MIN_PANEL_SIGNAL_RATIO = {MIN_PANEL_SIGNAL_RATIO} "
          f"at top-{SIGNAL_PANEL_K}%\n")
    print(f"  {'':5s}{'construct':26s} {'universe':>12s} {'treat/ctrl @panel':>18s}")
    for k, n in sorted(universe_sizes().items(), key=lambda kv: kv[1]):
        r = sig.get(k)
        why = []
        if n < MIN_COVERED_POSITIONS:
            why.append("thin universe")
        if r is not None and r <= MIN_PANEL_SIGNAL_RATIO:
            why.append("no editor signal")
        print(f"  {'DROP ' if why else '     '}{k:26s} {n:>12,} "
              f"{(f'{r:.2f}' if r is not None else 'no control'):>18s}"
              f"{('   ' + ', '.join(why)) if why else ''}")
    print(f"\nexcluded: {sorted(excluded())}")
