#!/usr/bin/env python3
"""manuscript_targets.py -- parse manuscript/sections/results.tex into the canonical
TARGET numbers for Tables 2-5, so the manuscript LaTeX itself is the single source of truth.

The reproduction harness (reproduce/check.py) diffs regenerated numbers against whatever this
parser emits, so editing the paper automatically re-targets the check -- there is no second copy
of the numbers to keep in sync.

Tables parsed (by \\label):
  tab:panel        -> Table 2  editing-burden panel (per editor x K%: #sites, idx, ctrl_idx, enr, ctrl_enr, tc)
  tab:translate    -> Table 3  endo->editor transfer (per editor: endo@{0.1,0.5,1}, editor@{0.1,0.5,1})
  tab:ablate       -> Table 4  baselines + modality ablation (per editor x modality: enr, burden, sp, auroc, auprc)
  tab:ablate_stop  -> Table 5  premature-stop ablation (per modality: enr, burden, sp, auroc, auprc)

Usage:
  python reproduce/manuscript_targets.py                 # pretty-print the parsed targets
  python reproduce/manuscript_targets.py --json out.json # dump structured JSON
"""
from __future__ import annotations
import argparse, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))

# WHICH MANUSCRIPT IS THE SOURCE OF TRUTH.
# The manuscript source is not part of this repository and there is no second copy of the numbers
# here, by design: the harness compares regenerated values with the paper, so it is given the
# paper explicitly rather than guessing at a tree on disk, which could silently validate against
# a stale copy.
def _manuscript_root():
    env = os.environ.get("MS_ROOT")
    if env:
        return os.path.normpath(env)
    raise SystemExit(
        "set MS_ROOT to the directory holding results.tex and supplementary.tex: this harness "
        "diffs regenerated numbers against the manuscript itself, so it has no numbers of its "
        "own to fall back on")

MS_SECTIONS = _manuscript_root()
RESULTS_TEX = os.path.join(MS_SECTIONS, "results.tex")
# The 6-figure restructure moved the numeric tables (tab:panel/translate/ablate/ablate_stop)
# from results.tex into supplementary.tex. Parse both so table bodies are found wherever they live.
SUPP_TEX = os.path.join(MS_SECTIONS, "supplementary.tex")

# editor block headers inside tab:panel (\multicolumn{7}{l}{\textit{ABE: global 0.493\%}})
# tab:panel block headers. The original pattern recognised only "ABE:", "CBE:" and "RtABE:" and
# reset the active editor to None on any other block, so the six constructs whose header carries a
# parenthesised name -- CBE (Cas12a-BE, PRJNA603291), ABE (TadA mutants, PRJNA660634), ADAR editor
# (RECODE), ADAR editor (REPAIR) and now the three PRJNA811343 constructs -- were never reproduced
# at all. This pattern captures the full label so every construct in the table is a target.
_PANEL_HEADER = re.compile(r"\\textit\{([^:}]+?):\s*global\s*([0-9.]+)\\%")
# Short, stable keys for the constructs the harness regenerates. Anything matched but not listed
# here is still parsed, keyed by its cleaned label, so a new table block cannot be silently dropped.
PANEL_KEY = {
    "ABE": "ABE", "CBE": "CBE", "RtABE": "RtABE",
    "CBE (Cas12a-BE, PRJNA603291)": "CBE_603291",
    "ABE (TadA mutants, PRJNA660634)": "ABE_660634",
    "ADAR editor (RECODE)": "RECODE",
    "ADAR editor (REPAIR)": "REPAIR",
    "ABE (ABE8e, PRJNA811343)": "ABE8e_811343",
    "ABE (ABE9, PRJNA811343)": "ABE9_811343",
    "ABE (ABE9.1, PRJNA811343)": "ABE9.1_811343",
}
# Both environments, because the supplement's numeric tables are longtables: a pattern that
# matched only {table} silently found none of them and the harness could not run at all.
_TABLE_ENV = re.compile(
    r"\\begin\{(table|longtable)\}.*?\\end\{\1\}", re.DOTALL)


def _clean(cell: str) -> str:
    """Strip LaTeX decoration from a single table cell, leaving a bare token."""
    s = cell
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)      # \textbf{9.46$\times$} -> 9.46$\times$
    s = re.sub(r"\$\^\{[*]+\}\$", "", s)               # significance $^{***}$
    s = re.sub(r"\^\{[*]+\}", "", s)
    s = s.replace(r"$\times$", "").replace(r"\times", "")
    s = s.replace(r"$\sim$", "~").replace(r"\sim", "~")
    s = s.replace(r"\%", "").replace("%", "")
    s = s.replace("{,}", "").replace(",", "")          # 1{,}012{,}026 -> 1012026
    s = s.replace("$", "").replace(r"\,", "").strip()
    return s


def _num(cell: str):
    """Extract the leading numeric value from a cleaned cell, or None. Handles ~1 (approx)."""
    s = _clean(cell)
    m = re.search(r"-?\d+\.?\d*", s)
    return float(m.group()) if m else None


def _rows(table_src: str):
    """Yield the list-of-cells for each data row (split on & , strip \\\\) within a tabular."""
    body = table_src
    # keep only between \midrule/\toprule region and \bottomrule
    for raw in body.split(r"\\"):
        line = raw.strip()
        if not line or line.startswith("%"):
            continue
        if any(k in line for k in (r"\toprule", r"\midrule", r"\bottomrule",
                                    r"\begin{tabular}", r"\end{tabular}", r"\begin{table}",
                                    r"\caption", r"\label", r"\centering", r"\small", r"\end{table}")):
            # a row line may still contain \midrule as a trailing token; strip and continue only if no & data
            if "&" not in line:
                continue
        if "&" not in line:
            continue
        # drop leading table keywords stuck to the first cell
        line = re.sub(r"\\(midrule|toprule|bottomrule)\b", "", line)
        cells = [c.strip() for c in line.split("&")]
        yield cells


def _find_table(tex: str, label: str) -> str:
    for match in _TABLE_ENV.finditer(tex):
        env = match.group(0)
        if f"\\label{{{label}}}" in env:
            return env
    raise KeyError(f"table with \\label{{{label}}} not found in the manuscript source")


PANEL_KS = [0.1, 0.5, 1.0, 5.0, 10.0, 20.0]


def parse_panel(tex: str) -> dict:
    """Table 2 (tab:panel). Returns {editor: {global: g, rows: {K: {sites,idx,ctrl_idx,enr,ctrl_enr,tc}}}}."""
    env = _find_table(tex, "tab:panel")
    out, editor = {}, None
    # scan chunk-by-chunk on the LaTeX row terminator; editor-header rows are \multicolumn (no '&')
    for chunk in env.split(r"\\"):
        line = chunk.strip()
        if not line or line.startswith("%"):
            continue
        # editor-block header: \multicolumn{7}{l}{\textit{<editor>: global ...}}. A RECOGNIZED editor
        # (ABE/CBE/RtABE) sets the active editor; ANY OTHER editor block -- the extra universes that
        # follow in the table (CBE Cas12a-BE, ABE TadA mutants, ADAR RECODE, ADAR REPAIR), which are
        # NOT Table-2 targets -- must RESET editor to None. Otherwise their rows are attributed to the
        # previously recognized editor, and the last such block (REPAIR: 5,655 / 4.717% / 11.43x)
        # silently overwrites the real RtABE rows (5,313 / 0.246% / 11.94x). This was the RtABE bug.
        if r"\multicolumn" in line and r"\textit{" in line:
            h = _PANEL_HEADER.search(line)
            if h:
                raw = re.sub(r"\s+", " ", h.group(1)).strip()
                # strip the universe-size aside some ADAR headers carry, e.g.
                # "ADAR editor (RECODE): global 0.475%; full 5.67M-site universe"
                editor = PANEL_KEY.get(raw, raw)
                out[editor] = {"global": float(h.group(2)), "rows": {}, "label": raw}
            else:
                editor = None
            continue
        if editor is None or "&" not in line:
            continue
        line = re.sub(r"\\(midrule|toprule|bottomrule)\b", "", line)
        cells = [c.strip() for c in line.split("&")]
        # tab:panel has SIX columns (K, #sites, index, control index, enrichment, control enr.).
        # The original parser required seven and so silently matched NO row at all, which made the
        # whole Table 2 check vacuous: every editor parsed with an empty "rows" dict and nothing was
        # ever compared. A seventh column (treated/control fold) existed in an earlier layout, so
        # both widths are accepted and the extra cell is read only when present.
        if len(cells) < 6:
            continue
        k = _num(cells[0])
        if k is None or k not in PANEL_KS:
            continue
        out[editor]["rows"][k] = {
            "sites": _num(cells[1]), "idx": _num(cells[2]), "ctrl_idx": _num(cells[3]),
            "enr": _num(cells[4]), "ctrl_enr": _num(cells[5]),
            "tc": _num(cells[6]) if len(cells) > 6 else None,
        }
    return out


def parse_translate(tex: str) -> dict:
    """Table 3 (tab:translate). {editor: {endo: {0.1,0.5,1}, editor: {0.1,0.5,1}}}."""
    env = _find_table(tex, "tab:translate")
    out = {}
    ED = {"CBE": "CBE", "ABE": "ABE", "RtABE": "RtABE"}
    for cells in _rows(env):
        name = cells[0].strip()
        key = next((v for k, v in ED.items() if name.startswith(k)), None)
        if key is None or len(cells) < 7:
            continue
        vals = [_num(c) for c in cells[1:7]]
        out[key] = {"endo": {0.1: vals[0], 0.5: vals[1], 1.0: vals[2]},
                    "editor": {0.1: vals[3], 0.5: vals[4], 1.0: vals[5]}}
    return out


_ABL_MODS = ["Structure only", "$k$-mer", "PWM", "RNA-FM only", "DeaminaFormer"]
_ABL_KEY = {"Structure only": "struct", "$k$-mer": "kmer", "PWM": "pwm",
            "RNA-FM only": "rnafm", "DeaminaFormer": "deaminaformer"}


def _mod_of(cell: str):
    c = cell.strip()
    for m, k in _ABL_KEY.items():
        if m.replace("$", "") in c.replace("$", ""):
            return k
    return None


def parse_ablate(tex: str) -> dict:
    """Table 4 (tab:ablate). {editor: {modality: {enr,burden,sp,auroc,auprc}}}. Editor may be a
    \\multirow cell (old layout) or a standalone row (the 6-figure restructure dropped multirow),
    so detect it either way and locate the modality + 5 numeric cells positionally."""
    env = _find_table(tex, "tab:ablate")
    out, editor = {}, None
    for chunk in env.split(r"\\"):
        if "&" not in chunk:
            # a standalone editor-name line (restructured layout): strip latex, must be exactly an editor
            bare = re.sub(r"[{}\\]", " ", re.sub(r"\\[a-zA-Z]+\*?", " ", chunk)).strip()
            if bare in ("CBE", "ABE", "ADAR"):
                editor = bare; out.setdefault(editor, {})
            continue
        cells = [c.strip() for c in re.sub(r"\\(midrule|toprule|bottomrule)\b", "", chunk).split("&")]
        # editor lives in the first cell of a block's opening row, either as \multirow{..}{CBE}
        # (old layout) or as a bare "CBE" glued above the first modality row (restructured layout,
        # where no \\ separates the editor line from the row below it).
        c0 = re.sub(r"[{}\\]", " ", re.sub(r"\\[a-zA-Z]+\*?", " ", cells[0]))
        med = re.search(r"\b(CBE|ABE|ADAR)\b", c0)
        if med:
            editor = med.group(1); out.setdefault(editor, {})
        if editor is None:
            continue
        # the modality cell is the first cell that names a known modality; 5 numeric cells follow it
        idx = next((i for i, c in enumerate(cells) if _mod_of(c) is not None), None)
        if idx is None or len(cells) < idx + 6:
            continue
        mod = _mod_of(cells[idx]); nums = cells[idx + 1:idx + 6]
        out[editor][mod] = {"enr": _num(nums[0]), "burden": _num(nums[1]),
                            "sp": _num(nums[2]), "auroc": _num(nums[3]), "auprc": _num(nums[4])}
    return out


def parse_ablate_stop(tex: str) -> dict:
    """Table 5 (tab:ablate_stop). {modality: {enr,burden,sp,auroc,auprc}}."""
    env = _find_table(tex, "tab:ablate_stop")
    out = {}
    for cells in _rows(env):
        if len(cells) < 6:
            continue
        mod = _mod_of(cells[0])
        if mod is None:
            continue
        out[mod] = {"enr": _num(cells[1]), "burden": _num(cells[2]),
                    "sp": _num(cells[3]), "auroc": _num(cells[4]), "auprc": _num(cells[5])}
    return out


# ==================================================================================================
# Tables 6-9 (analysis tables): tab:characterization / tab:specificity / tab:consequence /
# tab:pathogenic / tab:cancer. These are parsed by header signature (the three consequence/pathogenic/
# cancer tabulars share one table env, so _find_table by label is ambiguous -> locate each tabular block).
# ==================================================================================================
def _nums(cell: str):
    """All numeric tokens in a cleaned cell (e.g. '1.44 / 1.46' -> [1.44,1.46]; 'null'->[])."""
    s = _clean(cell)
    return [float(m) for m in re.findall(r"-?\d+\.?\d*", s)]


def _tabular_after(tex: str, marker: str) -> str:
    i = tex.find(marker)
    if i < 0:
        raise KeyError(f"marker not found: {marker!r}")
    j = tex.find(r"\end{tabular}", i)
    return tex[i:j if j > 0 else len(tex)]


def parse_characterization(tex: str) -> dict:
    """tab:characterization (Table 6). {editor: {'0.1%':{median,min}, '0.5%':..., '1%':..., 'phylop':x}}."""
    env = _find_table(tex, "tab:characterization")
    out = {}
    tiers = ["0.1%", "0.5%", "1%"]
    for cells in _rows(env):
        ed = cells[0].strip()
        if ed not in ("CBE", "ABE", "ADAR") or len(cells) < 5:
            continue
        row = {}
        for ti, tname in enumerate(tiers):
            ns = _nums(cells[1 + ti])            # 'X$\times$ [Y]' -> [X, Y]
            row[tname] = {"median": ns[0] if ns else None, "min": ns[1] if len(ns) > 1 else None}
        pv = _nums(cells[4])
        row["phylop"] = pv[0] if pv else None
        out[ed] = row
    return out


def parse_specificity(tex: str) -> dict:
    """tab:specificity (Table 5). Two interleaved halves per row: left OR (col2), right transfer (col3/4/5).
    Returns {'gene_OR': {key:val}, 'transfer': {editor: {auroc, ceiling}}}."""
    env = _find_table(tex, "tab:specificity")
    OR_KEYS = [("apobec", "APOBEC"), ("tada_aa", "TadA (ABE"), ("adar_rr", "ADAR (RECODE"),
               ("cyt_x_tada", "cytosine"), ("cyt_x_adar", None), ("tada_x_adar", "TadA")]
    gene_or, transfer = {}, {}
    for chunk in env.split(r"\\"):
        line = chunk.strip()
        if "&" not in line or any(k in line for k in (r"\toprule", r"\bottomrule", r"\begin{tabular}")):
            if "&" not in line:
                continue
        cells = [c.strip() for c in re.sub(r"\\(midrule|toprule|bottomrule)\b", "", line).split("&")]
        c0 = _clean(cells[0]) if cells else ""
        # left OR: label in col0, OR value = first number in col1 (5-col layout) or col0 itself
        if len(cells) >= 2:
            lab = cells[0]
            n1 = _nums(cells[1]) if len(cells) > 1 else []
            if "APOBEC" in lab:
                gene_or["apobec"] = n1[0] if n1 else None
            elif "TadA (ABE" in lab or ("TadA" in lab and "ABE" in lab and "ADAR" not in lab):
                gene_or["tada_aa"] = n1[0] if n1 else None
            elif "ADAR (RECODE" in lab:
                gene_or["adar_rr"] = n1[0] if n1 else None
            elif "cytosine" in lab and "adenine" in lab:
                gene_or["cyt_x_tada"] = n1[0] if n1 else None
            elif "cytosine" in lab and "ADAR" in lab:
                gene_or["cyt_x_adar"] = n1[0] if n1 else None
            elif "TadA" in lab and "ADAR" in lab:
                gene_or["tada_x_adar"] = n1[0] if n1 else None
        # right transfer: name / AUROC / Ceiling are the LAST three &-cells of a row. In the first row
        # col0 is \multicolumn{2} (4 cells total: [mc, name, auroc, ceiling]); other rows have 5 cells
        # ([label, OR, name, auroc, ceiling]). Take the last three either way.
        if len(cells) >= 4 and (r"\multicolumn" in cells[0] or len(cells) >= 5):
            name = _clean(cells[-3]); au = _nums(cells[-2]); ce = _nums(cells[-1])
            key = None
            if name.startswith("CBE"):
                key = "CBE"
            elif name.startswith("ABE"):
                key = "ABE"
            elif "RECODE" in name:
                key = "ADAR_RECODE"
            elif "REPAIR" in name:
                key = "ADAR_REPAIR"
            if key:
                transfer[key] = {"auroc": au[0] if au else None, "ceiling": ce[0] if ce else None}
    return {"gene_OR": gene_or, "transfer": transfer}


def parse_consequence(tex: str) -> dict:
    """tab:consequence (a) Table 7. {editor: {stopgain:{'0.1%','1%'}, missense:{'0.1%','1%'}, am, am_null}}."""
    block = _tabular_after(tex, r"\textit{(a) Protein consequence")
    out = {}
    for cells in _rows(block):
        ed = cells[0].strip()
        if ed not in ("CBE", "ABE") or len(cells) < 4:
            continue
        sg = _nums(cells[1]); ms = _nums(cells[2]); am = _nums(cells[3])
        out[ed] = {"stopgain": {"0.1%": (sg[0] if sg else None), "1%": (sg[1] if len(sg) > 1 else (sg[0] if sg else None))},
                   "missense": {"0.1%": (ms[0] if ms else None), "1%": (ms[1] if len(ms) > 1 else None)},
                   "am": am[0] if am else None, "am_null": am[1] if len(am) > 1 else None}
    return out


def parse_pathogenic(tex: str) -> dict:
    """tab:pathogenic (b) Table 8. {editor: {clinvar_top1, clinvar_top0.1_2star, gnomad_any, gnomad_common}}.
    non-numeric cells (n.s./n/a/null) -> None."""
    block = _tabular_after(tex, r"\textit{(b) Recreation")
    out = {}
    for cells in _rows(block):
        ed = cells[0].strip()
        if ed not in ("CBE", "ABE", "ADAR") or len(cells) < 5:
            continue
        def fn(c):
            n = _nums(c); return n[0] if n else None
        out[ed] = {"clinvar_top1": fn(cells[1]), "clinvar_top0.1_2star": fn(cells[2]),
                   "gnomad_any": fn(cells[3]), "gnomad_common": fn(cells[4])}
    return out


def parse_cancer(tex: str) -> dict:
    """tab:cancer (c) Table 9. {editor: {tsg_oncokb, tsg_cgc, onc, cmc}}. 'null'/'borderline' -> None."""
    block = _tabular_after(tex, r"\textit{(c) Cancer-driver")
    out = {}
    for cells in _rows(block):
        ed = cells[0].strip()
        if ed not in ("CBE", "ABE", "ADAR") or len(cells) < 4:
            continue
        tsg = _nums(cells[1]); onc = _nums(cells[2]); cmc = _nums(cells[3])
        out[ed] = {"tsg_oncokb": tsg[0] if tsg else None, "tsg_cgc": tsg[1] if len(tsg) > 1 else None,
                   "onc": onc[0] if onc else None, "cmc": cmc[0] if cmc else None}
    return out


def parse_all(results_tex: str = RESULTS_TEX) -> dict:
    with open(results_tex) as f:
        tex = f.read()
    # Concatenate the supplement so tables moved out of results.tex are still found.
    srcs = [os.path.relpath(results_tex, os.path.join(HERE, ".."))]
    if os.path.exists(SUPP_TEX) and os.path.abspath(SUPP_TEX) != os.path.abspath(results_tex):
        with open(SUPP_TEX) as f:
            tex += "\n" + f.read()
        srcs.append(os.path.relpath(SUPP_TEX, os.path.join(HERE, "..")))
    # A parser whose table has been relabelled or restructured since it was written reports that
    # it is unavailable, rather than stopping the whole harness or, worse, being re-pointed at a
    # different table whose columns it would misread. Anything listed under "unavailable" is a
    # target this harness no longer covers and has to be read as a gap, not as a pass.
    out = {"source": " + ".join(srcs), "unavailable": {}}
    parsers = [
        ("table2_panel", parse_panel),
        ("table3_translate", parse_translate),
        ("table4_ablate", parse_ablate),
        ("table5_stop", parse_ablate_stop),
        ("characterization", parse_characterization),
        ("specificity", parse_specificity),
        ("consequence", parse_consequence),
        ("pathogenic", parse_pathogenic),
        ("cancer", parse_cancer),
    ]
    for name, fn in parsers:
        try:
            parsed = fn(tex)
        except KeyError as exc:
            out[name] = None
            out["unavailable"][name] = str(exc).strip("'")
            continue
        if not parsed:
            # The table is still there but no row matched, which means its structure changed
            # under the parser. Reporting an empty result as success would let the harness
            # claim a clean run over zero cells, so it is a gap like any other.
            out[name] = None
            out["unavailable"][name] = ("table found but no row matched: its structure has "
                                        "changed since this parser was written")
            continue
        out[name] = parsed
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=RESULTS_TEX)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    t = parse_all(a.results)
    if a.json:
        json.dump(t, open(a.json, "w"), indent=2)
        print(f"wrote {a.json}")
    else:
        print(json.dumps(t, indent=2))


if __name__ == "__main__":
    main()
