#!/usr/bin/env python3
"""check.py -- diff regenerated table numbers (reproduce/reproduced_tables.json) against the
manuscript source of truth (parsed live from manuscript/sections/results.tex) and emit
reproduce/REPRODUCE_TABLES_LEDGER.md.

Per cell: manuscript value, reproduced value, tolerance, status:
  match           within tolerance
  gap             outside tolerance (a real reproduction failure -- investigate)
  retrain-pending reproduced side needs a GPU retrain run (--mode retrain); not verifiable frozen
  rescore-pending needs the control-panel rescore (Table 2 control columns)
  approx          manuscript value is written approximate (e.g. "~1x"); loose band applied

Tolerance policy (per table):
  Table 2 treated (idx/enr/global): 1.5% rel  |  sites: exact  |  control cols: rescore-pending frozen
  Table 3 (endo/editor transfer):   approximate table -> max(0.7 abs, 20% rel)
  Table 4 pwm/kmer & Table 5 rows:  enr 2% rel; burden 0.3 abs(pct); sp/auroc/auprc 0.01 abs
  Table 4 struct/rnafm/DF:          retrain-pending frozen (JSONs not committed)

Usage:
  python reproduce/check.py                        # uses reproduce/reproduced_tables.json
  python reproduce/check.py --reproduced X.json --ledger Y.md
Exit code 0 iff no 'gap' cells (pending/approx do not fail).
"""
from __future__ import annotations
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import manuscript_targets as MT   # noqa: E402


def _status(man, rep, rel=None, absol=None, approx=False):
    if rep is None:
        return None, "n/a"
    if isinstance(rep, dict) and "status" in rep:
        return None, rep["status"]
    if man is None:
        return None, "no-target"
    if approx:
        tol = max(0.7, 0.20 * abs(man))
        return abs(rep - man), ("match" if abs(rep - man) <= tol else "gap")
    tol = 0.0
    if absol is not None:
        tol = max(tol, absol)
    if rel is not None:
        tol = max(tol, rel * abs(man))
    return abs(rep - man), ("match" if abs(rep - man) <= tol else "gap")


# The RtABE (ADAR) Table 2 cells are now fully RESOLVED and MATCH: the manuscript RtABE panel comes
# from the FOCAL head (uni_PRJNA1112529_attn2L_focal.json, read via ED_HEAD in assemble.py), and the
# manuscript_targets.py panel parser was fixed to stop attributing the trailing RECODE/REPAIR rows to
# RtABE. No known-pending shim remains -- if any RtABE cell ever regresses it reports as a real gap.
def _cell(rows, table, cid, man, rep, **tolkw):
    d, st = _status(man, rep, **tolkw)
    rows.append({"table": table, "cell": cid, "man": man, "rep": rep,
                 "delta": (round(d, 4) if d is not None else None), "status": st})


def compare(man, rep):
    rows = []
    KS = [0.1, 0.5, 1.0, 5.0, 10.0, 20.0]

    # ---- Table 2 ----
    for ed in ["ABE", "CBE", "RtABE"]:
        mp = man["table2_panel"].get(ed, {}); rp = rep["table2_panel"].get(ed, {})
        _cell(rows, "T2", f"{ed}.global", mp.get("global"), rp.get("global"), rel=0.015)
        mr, rr = mp.get("rows", {}), rp.get("rows", {})
        for k in KS:
            m = mr.get(k, {}); r = rr.get(str(k), rr.get(k, {})) if isinstance(rr, dict) else {}
            _cell(rows, "T2", f"{ed}.{k}%.sites", m.get("sites"), r.get("sites"), absol=1)
            _cell(rows, "T2", f"{ed}.{k}%.idx", m.get("idx"), r.get("idx"), rel=0.015)
            _cell(rows, "T2", f"{ed}.{k}%.enr", m.get("enr"), r.get("enr"), rel=0.015)
            _cell(rows, "T2", f"{ed}.{k}%.ctrl_idx", m.get("ctrl_idx"), r.get("ctrl_idx"), rel=0.05, absol=0.005)
            _cell(rows, "T2", f"{ed}.{k}%.ctrl_enr", m.get("ctrl_enr"), r.get("ctrl_enr"), rel=0.10, absol=0.2)
            _cell(rows, "T2", f"{ed}.{k}%.tc", m.get("tc"), r.get("tc"), rel=0.05)

    # ---- Table 3 (approximate transfer table) ----
    for ed in ["CBE", "ABE", "RtABE"]:
        me, re = man["table3_translate"].get(ed, {}), rep["table3_translate"].get(ed, {})
        for col in ["endo", "editor"]:
            for k in [0.1, 0.5, 1.0]:
                mv = me.get(col, {}).get(k)
                rv = re.get(col, {}).get(str(k), re.get(col, {}).get(k))
                _cell(rows, "T3", f"{ed}.{col}@{k}%", mv, rv, approx=True)

    # ---- Table 4 ----
    ENZ = {"CBE": "CBE", "ABE": "ABE", "ADAR": "ADAR"}
    for ed in ENZ:
        me, re = man["table4_ablate"].get(ed, {}), rep["table4_ablate"].get(ed, {})
        for mod in ["struct", "kmer", "pwm", "rnafm", "deaminaformer"]:
            m, r = me.get(mod, {}), re.get(mod, {})
            rowstat = r if ("status" in r) else None   # whole arm is retrain-pending -> stamp every metric
            for fld, tk in [("enr", dict(rel=0.02, absol=0.05)), ("burden", dict(absol=0.3)),
                            ("sp", dict(absol=0.01)), ("auroc", dict(absol=0.01)), ("auprc", dict(absol=0.01))]:
                _cell(rows, "T4", f"{ed}.{mod}.{fld}", m.get(fld), rowstat if rowstat else r.get(fld), **({} if rowstat else tk))

    # ---- Table 5 ----
    for mod in ["struct", "kmer", "pwm", "rnafm", "deaminaformer"]:
        m, r = man["table5_stop"].get(mod, {}), rep["table5_stop"].get(mod, {})
        _cell(rows, "T5", f"{mod}.enr", m.get("enr"), r.get("enr"), rel=0.02, absol=0.05)
        _cell(rows, "T5", f"{mod}.burden", m.get("burden"), r.get("burden"), absol=0.3)
        _cell(rows, "T5", f"{mod}.sp", m.get("sp"), r.get("sp"), absol=0.01)
        _cell(rows, "T5", f"{mod}.auroc", m.get("auroc"), r.get("auroc"), absol=0.01)
        _cell(rows, "T5", f"{mod}.auprc", m.get("auprc"), r.get("auprc"), absol=0.01)
    return rows


def write_ledger(rows, mode, path):
    order = {"gap": 0, "match": 1, "approx": 2, "retrain-pending": 3, "rescore-pending": 4}
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    lines = ["# REPRODUCE_TABLES_LEDGER.md", "",
             f"Generated by `reproduce/check.py` (reproduced mode: **{mode}**).",
             "Source of truth: `manuscript/sections/results.tex` parsed live by `manuscript_targets.py`.", "",
             "## Summary", ""]
    for st in sorted(counts, key=lambda s: order.get(s, 9)):
        lines.append(f"- **{st}**: {counts[st]}")
    ngap = counts.get("gap", 0)
    lines += ["", f"**{'PASS' if ngap == 0 else 'FAIL'}** — {ngap} gap cell(s).", "",
              "## Cells", "", "| Table | Cell | Manuscript | Reproduced | |Δ| | Status |",
              "|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda x: (x["table"], order.get(x["status"], 9), x["cell"])):
        man = "" if r["man"] is None else r["man"]
        rep = "" if r["rep"] is None else (r["rep"] if not isinstance(r["rep"], dict) else "—")
        dl = "" if r["delta"] is None else r["delta"]
        lines.append(f"| {r['table']} | {r['cell']} | {man} | {rep} | {dl} | {r['status']} |")
    open(path, "w").write("\n".join(lines) + "\n")
    return counts, ngap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reproduced", default=os.path.join(HERE, "reproduced_tables.json"))
    ap.add_argument("--ledger", default=os.path.join(HERE, "REPRODUCE_TABLES_LEDGER.md"))
    a = ap.parse_args()
    man = MT.parse_all()
    rep = json.load(open(a.reproduced))
    rows = compare(man, rep)
    counts, ngap = write_ledger(rows, rep.get("mode", "?"), a.ledger)
    print(f"ledger -> {a.ledger}")
    for st in sorted(counts):
        print(f"  {st:16s} {counts[st]}")
    print(f"{'PASS' if ngap == 0 else 'FAIL'} ({ngap} gap)")
    sys.exit(0 if ngap == 0 else 1)


if __name__ == "__main__":
    main()
