#!/usr/bin/env python3
"""hp_table.py <construct> [head] -- epoch-20 held-out numbers for every finished sweep cell.

The baseline row (the construct's own published bs, lr 2e-3) is epoch 20 of the finished 30-epoch
curve, which used exactly that configuration, so it is never re-run. Head defaults to logmse and
must be 'focal' for the three ADAR constructs, whose filenames carry that head.
"""
import glob, json, os, sys

P = sys.argv[1]
HEAD = sys.argv[2] if len(sys.argv) > 2 else None
home = os.path.expanduser("~")
heads = [HEAD] if HEAD else ["logmse", "focal"]
rows, base_used = [], None
for h in heads:
    base = os.path.join(home, "curve", "curve_%s_attn2L_%s" % (P, h))
    hits = [f for f in sorted(glob.glob(base + "*.json"))
            if "matchedloss" not in f and "oofep" not in f]
    if not hits:
        continue
    base_used = h
    for f in hits:
        tag = os.path.basename(f)[len(os.path.basename(base)):].replace(".json", "").lstrip("_") or "BASELINE"
        r = json.load(open(f))
        pool = r.get("pooled") or []
        if len(pool) < 20 or pool[19].get("auroc") is None:
            continue
        p = pool[19]
        rows.append((tag, r.get("bs"), r.get("lr"), p["auroc"], p["enr_0.1pct"]))
    break
if not rows:
    print("no finished cells yet (looked for head %s)" % "/".join(heads)); raise SystemExit
b = next((r for r in rows if r[0] == "BASELINE"), None)
print("%s  head=%s" % (P, base_used))
print("%-10s %6s %-7s %8s %9s %8s" % ("cell", "bs", "lr", "AUROC", "enr0.1%", "dAUROC"))
for t, bs, lr, au, en in rows:
    d = "" if b is None else "%+.4f" % (au - b[3])
    print("%-10s %6s %-7s %8.4f %9.3f %8s" % (t, bs, lr, au, en, d))
if b:
    sp = max(r[3] for r in rows) - min(r[3] for r in rows)
    print("total AUROC spread across the grid: %.4f" % sp)
