#!/usr/bin/env python
"""Off-channel mismatch enrichment on the EXACT published panels. One numbering throughout.

Design:

  * The panel is ranked on the FULL published universe (meta x committed oof predictions), never on
    the subset that survived the join with the re-extraction. Panel membership is therefore the
    published panel by construction.
  * The ON-channel enrichment is NOT recomputed for reporting. It is quoted from the committed
    vendored artifact that the figure itself builds from, so this analysis cannot introduce a second
    set of Figure 2 values. The re-extracted on-channel index is kept ONLY as a validity guard and
    reported as a ratio near 1, not as an enrichment.
  * The OFF-channel lift is the one new number: off-channel index over the published panel positions
    divided by the off-channel index over the published universe, both using the re-extracted
    coverage so the coverage cancels. Positions absent from the re-extraction are excluded from
    both, and the support (panel positions available) is reported per construct.
  * SNP sensitivity: an unmasked homozygous germline variant shows a mismatch fraction near 1.0 in
    whichever channel it occupies, and one such site inside a ~5,000-position panel can dominate the
    panel index. Reported as a SEPARATE off-channel column, never applied to the on-channel, because
    changing the position set would change the published number and reintroduce a second numbering.

ADAR constructs use clip(treated - control, 0) per channel, matching the published ADAR definition,
which is applied at evaluation in both numerator and denominator.
"""
import glob, json, os
import numpy as np, pandas as pd

# Where the inputs live. The original runs read them from fixed mount points; set
# BERNAMAP_DATA to the directory holding them, or set the per-input variable below.
DATA_ROOT = os.environ.get("BERNAMAP_DATA", os.path.expanduser("~/be-rnamap-data"))


OFF = os.path.join(DATA_ROOT, "offchan", "perpos")
UNI = os.path.join(DATA_ROOT, "phase4_out")
XF  = os.path.join(DATA_ROOT, "adar_xfer")
VEND = "/tmp/phase4_panels"
KS = (0.001, 0.005, 0.01, 0.05)
SNP_THR = 0.9

DNA = [  # construct tag, universe name, sense base, label
    ("PRJNA565401_ABEmax",     "A", "ABEmax (565401)"),
    ("miniABEmax-V82G_565401", "A", "miniABEmax-V82G (565401)"),
    ("PRJNA811343_ABE8e",      "A", "ABE8e (811343)"),
    ("PRJNA811343_ABE9",       "A", "ABE9 (811343)"),
    ("PRJNA811343_ABE9.1",     "A", "ABE9.1 (811343)"),
    ("ABE8e_1086170",          "A", "ABE8e (1086170)"),
    ("ABEmax_660112",          "A", "ABEmax (660112)"),
    ("E59A-V106W_660634",      "A", "ABEmax-E59A/V106W (660634)"),
    ("PRJNA498063",            "C", "BE3 (498063)"),
    ("BE4max_660112",          "C", "BE4max (660112)"),
    ("BE4max-A3A_660112",      "C", "BE4max-A3A (660112)"),
]
ADAR = [  # arm tag, published sites table, focal oofpred, published enr, label
    ("RtABE",    f"{XF}/adar_universe_sites.parquet",
     f"{XF}/uni_PRJNA1112529_attn2L_focal_oofpred.parquet", 11.94, "ADAR2DD-E488Q (1112529)"),
    ("RECODE",   os.path.join(DATA_ROOT, "recode_repair", "universe", "RECODE_sites.parquet"),
     f"{XF}/uni_RECODE_attn2L_focal_oofpred.parquet", 9.05, "MCP-ADAR1dd / RECODE"),
    ("REPAIRv1", os.path.join(DATA_ROOT, "recode_repair", "universe", "REPAIR_sites.parquet"),
     f"{XF}/uni_REPAIR_attn2L_focal_oofpred.parquet", 11.43, "REPAIRv1"),
]
CHAN = {"A": ("A>G", "A>C", "A>T"), "C": ("C>T", "C>A", "C>G")}


def vendored(uni):
    """Committed top-0.1% enrichment and global index: the figure's own data source."""
    for n in (f"uni_{uni}_attn2L_logmse_canon.json", f"uni_{uni}_attn2L_logmse.json"):
        p = os.path.join(VEND, n)
        if os.path.exists(p):
            j = json.load(open(p))
            return j["global_index"], {r["K"]: r["enr"] for r in j["rows"]}, n
    return None, None, None


def pool(pattern):
    fs = sorted(glob.glob(pattern))
    if not fs:
        return None, 0
    d = pd.concat([pd.read_parquet(f, columns=["chrom", "pos", "cov", "ed_on", "ed_t1", "ed_t2"])
                   for f in fs], ignore_index=True)
    return d.groupby(["chrom", "pos"], as_index=False, sort=False).sum(), len(fs)


def oofpath(uni):
    for n in (f"uni_{uni}_attn2L_logmse_canon_oofpred.parquet",
              f"uni_{uni}_attn2L_logmse_oofpred.parquet"):
        p = os.path.join(UNI, n)
        if os.path.exists(p):
            return p, n
    return None, None


def lift(ed, cov, panel_mask, uni_mask):
    """off-channel lift = index over published panel / index over published universe."""
    gp = ed[uni_mask].sum() / max(cov[uni_mask].sum(), 1e-9)
    pp = ed[panel_mask].sum() / max(cov[panel_mask].sum(), 1e-9)
    return pp / max(gp, 1e-12)


def do_dna(tag, base, label):
    g_pub, vend, vname = vendored(tag)
    metas = sorted(glob.glob(f"{UNI}/uni_{tag}/meta_*.parquet"))
    oofp, oname = oofpath(tag)
    if not metas or oofp is None or vend is None:
        return {"construct": label, "status": "missing universe, oof or vendored artifact"}
    m = pd.concat([pd.read_parquet(f, columns=["chrom", "pos", "cov_t", "rate_t"]) for f in metas],
                  ignore_index=True)
    uni = m.merge(pd.read_parquet(oofp), on=["chrom", "pos"], how="inner")

    # RANK ON THE FULL PUBLISHED UNIVERSE: panel membership is the published panel, not a subset.
    order = np.argsort(-uni.oof_pred.values)
    uni["_rank"] = np.empty(len(uni), np.int64)
    uni.loc[uni.index[order], "_rank"] = np.arange(len(uni))
    n_uni = len(uni)

    off, nbam = pool(f"{OFF}/{tag}__*.parquet")
    if off is None:
        return {"construct": label, "status": "no re-extracted BAMs"}
    d = uni.merge(off, on=["chrom", "pos"], how="inner")

    cov = d["cov"].values.astype(float)
    ch = dict(zip(CHAN[base], (d.ed_on.values.astype(float), d.ed_t1.values.astype(float),
                               d.ed_t2.values.astype(float))))
    frac = np.maximum.reduce([np.divide(v, cov, out=np.zeros_like(cov), where=cov > 0)
                              for v in ch.values()])
    nosnp = frac <= SNP_THR
    rank = d["_rank"].values
    cov_t, rate_t = d.cov_t.values.astype(float), d.rate_t.values.astype(float)

    on_lbl = CHAN[base][0]
    guard_pub = 100 * (rate_t * cov_t).sum() / cov_t.sum()
    guard_new = 100 * ch[on_lbl].sum() / cov.sum()

    out = {"construct": label, "universe": tag, "family": "TadA" if base == "A" else "APOBEC",
           "n_bam": nbam, "n_universe_published": int(n_uni), "n_joined": int(len(d)),
           "vendored_artifact": vname, "oof_artifact": oname,
           "published_global_index_pct": g_pub,
           "published_enr": {str(k): vend[k] for k in (0.1, 0.5, 1.0, 5.0)},
           "guard_global_ratio": round(guard_new / max(guard_pub, 1e-12), 4),
           "snp_like_excluded": int((~nosnp).sum()), "rows": []}
    for k in KS:
        npanel = max(1, int(k * n_uni))
        pm = rank < npanel                       # published panel positions that we have
        row = {"K_pct": round(k * 100, 3), "n_panel_published": npanel,
               "n_panel_available": int(pm.sum()),
               "panel_support": round(pm.sum() / npanel, 4),
               "reextracted_on_enr": round(lift(ch[on_lbl], cov, pm, np.ones(len(d), bool)), 3)}
        for c in CHAN[base]:
            row[f"off_{c}"] = round(lift(ch[c], cov, pm, np.ones(len(d), bool)), 3)
            row[f"off_{c}_nosnp"] = round(lift(ch[c], cov, pm & nosnp, nosnp), 3)
            row[f"reads_{c}"] = int(ch[c][pm].sum())
        out["rows"].append(row)
    out["status"] = "ok"
    return out


def do_adar(tag, sites, predp, pub01, label):
    t, nt = pool(f"{OFF}/{tag}_t__*.parquet")
    c, nc = pool(f"{OFF}/{tag}_c__*.parquet")
    if t is None or c is None:
        return {"construct": label, "status": f"missing arm (t {nt}, c {nc})"}
    t = t.rename(columns={"cov": "rcov_t", **{x: f"{x}_t" for x in ("ed_on", "ed_t1", "ed_t2")}})
    c = c.rename(columns={"cov": "rcov_c", **{x: f"{x}_c" for x in ("ed_on", "ed_t1", "ed_t2")}})
    pub = pd.read_parquet(sites, columns=["chrom", "pos", "cov_t", "rate_t", "cov_c", "rate_c"])
    uni = pd.read_parquet(predp).merge(pub, on=["chrom", "pos"], how="inner")
    order = np.argsort(-uni.oof_pred.values)
    uni["_rank"] = np.empty(len(uni), np.int64)
    uni.loc[uni.index[order], "_rank"] = np.arange(len(uni))
    n_uni = len(uni)

    d = uni.merge(t, on=["chrom", "pos"], how="inner").merge(c, on=["chrom", "pos"], how="inner")
    covT, covC = d.rcov_t.values.astype(float), d.rcov_c.values.astype(float)
    def rate(col, cv, arm):
        v = d[f"{col}_{arm}"].values.astype(float)
        return np.divide(v, cv, out=np.zeros_like(cv), where=cv > 0)
    CH = ("A>G", "A>C", "A>T"); COLS = ("ed_on", "ed_t1", "ed_t2")
    delta = {ck: np.clip(rate(col, covT, "t") - rate(col, covC, "c"), 0, None) * covT
             for ck, col in zip(CH, COLS)}
    frac = np.maximum.reduce([rate(col, covT, "t") for col in COLS])
    nosnp = frac <= SNP_THR
    rank = d["_rank"].values
    dpub = np.clip(d.rate_t.values.astype(float) - d.rate_c.values.astype(float), 0, None)
    gp = 100 * (dpub * d.cov_t.values.astype(float)).sum() / d.cov_t.values.astype(float).sum()
    gn = 100 * delta["A>G"].sum() / covT.sum()

    out = {"construct": label, "universe": tag, "family": "ADAR",
           "n_bam": f"{nt}t+{nc}c", "n_universe_published": int(n_uni), "n_joined": int(len(d)),
           "published_enr": {"0.1": pub01}, "guard_global_ratio": round(gn / max(gp, 1e-12), 4),
           "snp_like_excluded": int((~nosnp).sum()), "rows": []}
    for k in KS:
        npanel = max(1, int(k * n_uni)); pm = rank < npanel
        row = {"K_pct": round(k * 100, 3), "n_panel_published": npanel,
               "n_panel_available": int(pm.sum()), "panel_support": round(pm.sum() / npanel, 4),
               "reextracted_on_enr": round(lift(delta["A>G"], covT, pm, np.ones(len(d), bool)), 3)}
        for ck in CH:
            row[f"off_{ck}"] = round(lift(delta[ck], covT, pm, np.ones(len(d), bool)), 3)
            row[f"off_{ck}_nosnp"] = round(lift(delta[ck], covT, pm & nosnp, nosnp), 3)
            row[f"reads_{ck}"] = int(d[f"{COLS[CH.index(ck)]}_t"].values[pm].sum())
        out["rows"].append(row)
    out["status"] = "ok"
    return out


if __name__ == "__main__":
    res = [do_dna(*x) for x in DNA] + [do_adar(*x) for x in ADAR]
    json.dump(res, open(os.path.join(OFF_OUT := os.path.join(DATA_ROOT, "offchan", "offchan_final.json")), "w"), indent=1)
    print("wrote", OFF_OUT, "\n")
    hdr = (f"{'construct':28s} {'fam':7s} {'pub':>7s} {'guard':>6s} {'sup':>6s} "
           f"{'off1':>6s} {'off2':>6s} {'off1*':>6s} {'off2*':>6s}")
    print(hdr); print("-" * len(hdr))
    for r in res:
        if r.get("status") != "ok":
            print(f"{r['construct']:28s} {r['status']}"); continue
        g = r["rows"][0]
        ks = [k for k in g if k.startswith("off_") and not k.endswith("_nosnp")]
        o1, o2 = ks[1], ks[2]
        print(f"{r['construct']:28s} {r['family']:7s} {r['published_enr']['0.1']:7.2f} "
              f"{r['guard_global_ratio']:6.3f} {g['panel_support']:6.1%} "
              f"{g[o1]:6.2f} {g[o2]:6.2f} {g[o1+'_nosnp']:6.2f} {g[o2+'_nosnp']:6.2f}")
    print("\n* = SNP-like positions (any channel fraction > 0.9) excluded")
