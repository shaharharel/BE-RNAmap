#!/usr/bin/env python3
"""endo_panel14.py -- what panel enrichment can an ENDOGENOUS-trained model give on all fourteen
base-editor constructs?

THE QUESTION. The manuscript reports in-distribution panels: a BE-RNAmap trained on a construct's
own off-target universe, scored out-of-fold on that universe. It never asks the deployment question,
which is what a model that has NEVER seen base-editor data can deliver. That model is trained only on
endogenous editing (natural deaminase preference), and applied zero-shot.

THE STRUCTURE, which is the point of running all fourteen rather than one. Human cells have
endogenous rAPOBEC1 and endogenous ADAR. They have NO endogenous TadA. So the eight TadA constructs
are not a transfer that might fail, they are the NEGATIVE CONTROL, and the prediction is sharp:
  endo rAPOBEC1 -> the 3 APOBEC-family CBE constructs   should transfer
  endo ADAR     -> the 3 ADAR-based editor constructs   should transfer
  either source -> the 8 TadA constructs                should be flat (enr ~1x, AUROC ~0.5)
A transfer that worked on TadA would be the more interesting result and is reported as found.

WHY THE TWO EXISTING RUNS WERE NOT ENOUGH. endo_apobec_panel.py (rAPOBEC1 v4, BE-RNAmap-small with
RNA-FM, 4.186x on PRJNA498063) and endo_panel.py (a motif84+loop9 HistGradientBoosting, 1.133x on the
same target) differ in BOTH the endo training set and the feature set, so their numbers are not
comparable to each other, and together they covered two constructs of fourteen with no ADAR at all.
Here every row uses the SAME architecture (BE-RNAmap-small: edited-base RNA-FM 640 + hand 93) and
the SAME featurisation function, so a difference between two cells is a difference in biology.

PROTOCOL, copied not rewritten (arms_matched.py, adar_matched.py):
  rows        the construct's meta shards for the eleven; for the ADAR three the DE-DUPLICATED
              (chrom,pos) join of its sites table to its prediction, since a plain inner merge
              multiplies rows through overlapping gene annotations
  germline    rate_t >= 0.9 dropped, before everything else
  enrichment  coverage-weighted editing index of the top K% by score / the index over all the same
              rows; the metric function is lifted from arms_matched.metrics and widened to a K grid
  AUROC       positives at rate_t >= 0.01
  Spearman    among positives only (over the whole universe it measures tie-breaking among zeros)
  references  on the SAME rows: the exo in-distribution BE-RNAmap out-of-fold prediction, and a
              5-mer table fit out-of-fold by gene, so a reader can see whether endo transfer beats a
              lookup table

STRAND. The published per-site features are transcript-oriented: the centre base of hand[0:84] is C on
every CBE universe and A on every ABE universe, and the endo training sequences are likewise A- or
C-centred. The ADAR sites tables are GENOMIC, and on the minus strand hg38 carries T at the edited
position. Windows built for the ADAR three are therefore reverse-complemented on the minus strand
before featurisation, and the centre base is asserted to be A. (Note for the record: adar_motif.py and
adar_matched.py read the plus strand without reverse-complementing. For a table fit out-of-fold on that
same construct that is a weakening rather than an error, since the centre base still encodes the
strand, but it is not usable here, where the model was trained on transcript-oriented windows.)

ADAR ROW COUNT. All fourteen constructs, the ADAR three included, are measured on their FULL
universes (5.3M to 5.7M rows for the ADAR three), with both references recomputed on exactly those
rows. Features are read from the per-shard store under out/uni_<name>/
(meta_/rnafm_/hand_/contact_), so Vienna folding and RNA-FM are gathered rather than recomputed.
See stage_adar_full below; --adar-n survives only for ad-hoc debugging and is not how any
reported number was produced.

STAGES (all cached under --work, so a preemption resumes):
  endo        featurise the endogenous training sets and fit the two source models
  uni         score the eleven non-ADAR universes
  adar-prep   build ADAR rows and emit 201-nt windows for folding elsewhere
  adar-score  consume the folded loop9, featurise, score the ADAR three
  collect     assemble the matrix JSON

Usage:
  python endo_panel14.py --stage endo,uni,adar-prep
  (fold the windows on a CPU box with endo_panel14_fold.py, which writes loop9_<name>.npy)
  python endo_panel14.py --stage adar-score,collect
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# Where the inputs live. The original runs read them from fixed mount points; set
# BERNAMAP_DATA to the directory holding them, or set the per-input variable below.
DATA_ROOT = os.environ.get("BERNAMAP_DATA", os.path.expanduser("~/be-rnamap-data"))

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from parity_feats import motif84, loop_feats                      # noqa: E402

ROOT = os.environ.get("BE_ROOT", os.path.join(DATA_ROOT, "phase4_out"))
XFER = os.environ.get("ADAR_DIR", os.path.join(DATA_ROOT, "adar_xfer"))
FASTA = os.environ.get("FASTA", os.path.join(DATA_ROOT, "ref", "hg38.fa"))
SEED = 0
HI, HOT = 0.9, 0.01                                               # germline cut, positive cut
KS = (0.0001, 0.001, 0.005, 0.01, 0.05, 0.10)                     # 0.01% .. 10%
RNAFM_C0, RNAFM_C1 = 1920, 2560                                   # the edited-base (centre) pool block
WIN, MK = 100, 10                                                 # +/-100 nt window, +/-10 nt one-hot

# ---------------------------------------------------------------------------------------------
# the fourteen constructs
# ---------------------------------------------------------------------------------------------
# family is the DEAMINASE ORIGIN, which is what the prediction is about:
#   TadA      engineered from a bacterial tRNA adenosine deaminase, no human endogenous counterpart
#   rAPOBEC1  rat APOBEC1, the human endogenous APOBEC1 orthologue
#   APOBEC3A  human, same family as the endogenous APOBEC source
#   ADAR1/2   human, the endogenous ADAR source itself
UNI = {
    "PRJNA565401_ABEmax":     ("TadA", "uni_PRJNA565401_ABEmax_attn2L_logmse_canon_oofpred.parquet"),
    "ABEmax_660112":          ("TadA", "uni_ABEmax_660112_attn2L_logmse_oofpred.parquet"),
    "PRJNA811343_ABE8e":      ("TadA", "uni_PRJNA811343_ABE8e_attn2L_logmse_canon_oofpred.parquet"),
    "ABE8e_1086170":          ("TadA", "uni_ABE8e_1086170_attn2L_logmse_oofpred.parquet"),
    "PRJNA811343_ABE9":       ("TadA", "uni_PRJNA811343_ABE9_attn2L_logmse_canon_oofpred.parquet"),
    "PRJNA811343_ABE9.1":     ("TadA", "uni_PRJNA811343_ABE9.1_attn2L_logmse_canon_oofpred.parquet"),
    "miniABEmax-V82G_565401": ("TadA", "uni_miniABEmax-V82G_565401_attn2L_logmse_oofpred.parquet"),
    "E59A-V106W_660634":      ("TadA", "uni_E59A-V106W_660634_attn2L_logmse_oofpred.parquet"),
    "PRJNA498063":            ("rAPOBEC1", "uni_PRJNA498063_attn2L_logmse_oofpred.parquet"),
    "BE4max_660112":          ("rAPOBEC1", "uni_BE4max_660112_attn2L_logmse_oofpred.parquet"),
    "BE4max-A3A_660112":      ("APOBEC3A", "uni_BE4max-A3A_660112_attn2L_logmse_oofpred.parquet"),
}
ADAR = {
    "RtABE_1112529":  ("ADAR2", "uni_PRJNA1112529_attn2L_focal_oofpred.parquet", "adar_universe_sites.parquet"),
    "REPAIR_414340":  ("ADAR2", "uni_REPAIR_attn2L_focal_oofpred.parquet", "REPAIR_sites.parquet"),
    "RECODE_1393754": ("ADAR1", "uni_RECODE_attn2L_focal_oofpred.parquet", "RECODE_sites.parquet"),
}
ORDER = list(UNI) + list(ADAR)

# the two endogenous sources. Both are binary catalogues (edited site vs matched unedited site), so
# both models are fit with BCE and used as rankers.
ENDO = {
    "endo_rAPOBEC1": dict(
        path=os.path.expanduser("~/apobec1_v4_cancer_with_negatives.csv"),
        note="apobec1 v4 (Rosenberg 2011 + Blanc 2014 rAPOBEC1 RNA editing, matched negatives), "
             "968 sites, 201-nt C-centred flanking_seq, binary is_edited",
        transfers_to="rAPOBEC1, APOBEC3A"),
    # The matched source for BE4max-A3A. It exists because the rAPOBEC1 model takes 0.47x there,
    # below the genome-wide index: A3A prefers YTCA (86.1% of its sites are TC) where rAPOBEC1
    # prefers AC in an AU-rich mooring context, so "APOBEC" is not the unit of transfer, the
    # enzyme is. Rows are sites-disjoint from the BE4max-A3A universe by construction: 3,523 of
    # the 10,349 endogenous positions occur in that universe and all of them are dropped, because
    # the headline is a top-0.1% panel of only 4,890 rows and memorised sites could otherwise fill
    # about half of it. a3a_endo_sites_all.parquet holds the undropped set for the sensitivity.
    "endo_A3A": dict(
        path=os.path.join(DATA_ROOT, "a3a", "a3a_endo_sites.parquet"),
        note="APOBEC3A endogenous C-to-U sites vs matched unedited C, sites-disjoint from the "
             "BE4max-A3A universe, 6,826 sites (2,086 positive) / 1,322 1-Mb loci, 201-nt "
             "C-centred seq201, binary label",
        transfers_to="APOBEC3A"),
    # The SENSITIVITY twin of endo_A3A: identical recipe, fitted on the undropped 10,349 sites,
    # 3,523 of which occur in the BE4max-A3A universe it is then scored on. It is not a candidate
    # for the figure. Its only job is to measure what the disjoint fit gives up, because the
    # difference between the two IS the size of the memorisation: the model sees a 201-nt window,
    # a genomic position carries the same window in both datasets, and 83% of the shared positives
    # are hot in the target against a 1.9% base rate, so those rows can be recited rather than
    # predicted. If the two numbers agree, the precaution cost nothing and we can say so.
    "endo_A3A_all": dict(
        path=os.path.join(DATA_ROOT, "a3a", "a3a_endo_sites_all.parquet"),
        note="SENSITIVITY ONLY, not reported as transfer: the same APOBEC3A source without the "
             "sites-disjoint restriction, 10,349 sites (5,174 positive)",
        transfers_to="APOBEC3A"),
    "endo_ADAR": dict(
        path=os.path.expanduser("~/adar/adar_endo_sites.parquet"),
        note="REDIportal A-to-I catalogue vs matched unedited A, 59,458 sites / 11,620 genes, "
             "201-nt A-centred seq201, binary label",
        transfers_to="ADAR1, ADAR2"),
}


# ---------------------------------------------------------------------------------------------
# BE-RNAmap-small (the endo architecture, identical for every source row)
# ---------------------------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, d=96, h=4, ff=192):
        super().__init__()
        self.a = nn.MultiheadAttention(d, h, batch_first=True, dropout=0.1)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))

    def forward(self, x):
        a, _ = self.a(self.n1(x), self.n1(x), self.n1(x))
        x = x + a
        return x + self.ff(self.n2(x))


class AttnEB(nn.Module):
    """Edited-base RNA-FM (640) + hand (93 = motif84 | Vienna loop9) tokens, 2 layers, CLS head."""

    def __init__(self, d=96, layers=2):
        super().__init__()
        self.rn, self.hd = nn.Linear(640, d), nn.Linear(93, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.blk = nn.ModuleList([Block(d) for _ in range(layers)])
        self.ln, self.head = nn.LayerNorm(d), nn.Linear(d, 1)

    def forward(self, c, h):
        x = torch.stack([self.cls.expand(c.shape[0], -1, -1).squeeze(1), self.rn(c), self.hd(h)], 1)
        for b in self.blk:
            x = b(x)
        return self.head(self.ln(x[:, 0])).squeeze(-1)


def fit_model(C, H, y, tr, dev, epochs=40, bs=256, lr=2e-3, seed=SEED):
    torch.manual_seed(seed)
    net = AttnEB().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    yt = torch.from_numpy(y.astype(np.float32))
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(tr))
        for i in range(0, len(tr), bs):
            g = tr[perm[i:i + bs].numpy()]
            opt.zero_grad()
            out = net(torch.from_numpy(C[g]).to(dev).float(), torch.from_numpy(H[g]).to(dev).float())
            F.binary_cross_entropy_with_logits(out, yt[torch.from_numpy(g)].to(dev)).backward()
            opt.step()
    return net


def predict(net, C, H, dev, bs=16384):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(C), bs):
            j = min(i + bs, len(C))
            out.append(torch.sigmoid(net(torch.from_numpy(C[i:j]).to(dev).float(),
                                         torch.from_numpy(H[i:j]).to(dev).float())).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------------------------
def _hand93_one(s):
    h = np.zeros(93, np.float32)
    h[:84] = motif84(s)
    lf = loop_feats(s)
    if lf is not None:
        h[84:] = lf
    return h


def hand93(seqs_u, procs=None):
    """motif84 (+/-10 one-hot) | Vienna loop9, the exact 93-d block stored as hand_*.npy[:, :93].

    Folding dominates (47 ms a site), so it is spread over processes; the per-site function is the
    verbatim parity_feats pair, so the result is byte-identical to the serial form.
    """
    procs = procs or max(1, (os.cpu_count() or 2) - 1)
    H = np.zeros((len(seqs_u), 93), np.float32)
    with Pool(procs) as p:
        for i, h in enumerate(p.imap(_hand93_one, seqs_u, chunksize=64)):
            H[i] = h
            if i and i % 20000 == 0:
                print(f"    [hand93] {i:,}/{len(seqs_u):,}", flush=True)
    return H


def rnafm_center(seqs_u, chunk=250000, batch=384):
    """(N,640) the edited-base pool, cols 1920:2560 of the stored multipool. Chunked to bound RAM."""
    from featurize_universe import rnafm_winmean
    out = np.zeros((len(seqs_u), 640), np.float16)
    for i in range(0, len(seqs_u), chunk):
        j = min(i + chunk, len(seqs_u))
        out[i:j] = rnafm_winmean(list(seqs_u[i:j]), batch)[:, RNAFM_C0:RNAFM_C1]
        print(f"    [rnafm] {j:,}/{len(seqs_u):,}", flush=True)
    return out


_COMP = str.maketrans("ACGTN", "TGCAN")


def windows_from_fasta(chrom, pos, strand, fa, w=WIN):
    """Transcript-oriented +/-w windows as U-form strings; minus strand reverse-complemented."""
    out = np.empty(len(pos), dtype=object)
    for ch in pd.unique(chrom):
        m = np.flatnonzero(chrom == ch)
        ps = pos[m]
        lo = max(int(ps.min()) - w - 1, 0)
        hi = int(ps.max()) + w
        try:
            seq = fa.fetch(ch, lo, hi).upper()
        except (KeyError, ValueError):
            out[m] = "N" * (2 * w + 1)
            continue
        flat = np.frombuffer(seq.encode(), dtype="S1").astype("U1")
        idx = ps[:, None] - 1 - w - lo + np.arange(2 * w + 1)[None, :]
        ok = (idx >= 0) & (idx < len(flat))
        arr = np.full(idx.shape, "N", dtype="U1")
        arr[ok] = flat[idx[ok]]
        rows = ["".join(r) for r in arr]
        st = strand[m]
        out[m] = [(r if s != "-" else r.translate(_COMP)[::-1]).replace("T", "U")
                  for r, s in zip(rows, st)]
    return out.tolist()


def kmer5_code(onehot84):
    """5-mer identity (positions -2..+2) as an int code from the +/-10 one-hot block; -1 where N."""
    n = len(onehot84)
    code = np.zeros(n, np.int32)
    bad = np.zeros(n, bool)
    for k, j in enumerate(range(MK - 2, MK + 3)):
        blk = np.asarray(onehot84[:, j * 4:(j + 1) * 4], np.float32)
        s = blk.sum(1)
        bad |= s < 0.5
        code = code * 4 + blk.argmax(1).astype(np.int32)
    code[bad] = -1
    return code


def kmer_oof(code, rate, gene, y, seed=SEED):
    """5-mer floor: mean observed rate per 5-mer, fit out-of-fold on gene-disjoint folds."""
    p = np.zeros(len(rate), np.float32)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(
            np.zeros(len(rate)), y, gene):
        tab = pd.Series(rate[tr]).groupby(code[tr]).mean()
        p[te] = tab.reindex(code[te]).fillna(rate[tr].mean()).values
    return p


# ---------------------------------------------------------------------------------------------
# the metric, lifted from arms_matched.metrics and widened to the K grid
# ---------------------------------------------------------------------------------------------
def metrics(score, rate, cov):
    ed = rate * cov
    G = 100.0 * ed.sum() / max(cov.sum(), 1e-9)
    order = np.argsort(-score)
    ced, ccov = np.cumsum(ed[order]), np.cumsum(cov[order])
    enr = {}
    for k in KS:
        kk = max(1, int(k * len(score)))
        enr[f"{k * 100:g}"] = round(float((100.0 * ced[kk - 1] / max(ccov[kk - 1], 1e-9)) / max(G, 1e-9)), 3)
    y = (rate >= HOT).astype(np.int8)
    au = float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else float("nan")
    pos = np.flatnonzero(y)
    sp = float(spearmanr(score[pos], rate[pos]).statistic) if len(pos) > 1000 else float("nan")
    return {"auroc": round(au, 4), "enr": enr, "spearman_pos": round(sp, 4), "n_pos": int(y.sum())}


# ---------------------------------------------------------------------------------------------
# stage: endo
# ---------------------------------------------------------------------------------------------
def load_endo_source(key):
    cfg = ENDO[key]
    if key == "endo_rAPOBEC1":
        d = pd.read_csv(cfg["path"])
        seqs = d.flanking_seq.astype(str).str.upper().tolist()
        y = d.is_edited.values.astype(int)
        # no gene column; group by 1 Mb locus so a positive and its matched negative cannot split
        grp = (d.chr.astype(str) + ":" + (d.start.astype(np.int64) // 1_000_000).astype(str)).values
    else:
        d = pd.read_parquet(cfg["path"])
        seqs = d.seq201.astype(str).str.upper().tolist()
        y = d.label.values.astype(int)
        grp = d.gene.astype(str).values
    assert all(len(s) == 201 for s in seqs), f"{key}: not all sequences are 201 nt"
    assert set("".join(seqs[:500])) <= set("ACGUN"), f"{key}: sequences are not U-form"
    return seqs, y, grp


def stage_endo(work, dev):
    out = {}
    for key in ENDO:
        cpath, hpath, ypath = (os.path.join(work, f"endo_{key}_{t}.npy") for t in ("C", "H", "y"))
        meta_p = os.path.join(work, f"endo_{key}_meta.json")
        if not (os.path.exists(cpath) and os.path.exists(hpath)):
            seqs, y, grp = load_endo_source(key)
            print(f"[endo:{key}] {len(seqs):,} sites, pos={y.mean():.3f} -- featurising", flush=True)
            H = hand93(seqs)
            C = rnafm_center(seqs)
            np.save(cpath, C)
            np.save(hpath, H)
            np.save(ypath, y)
            pd.DataFrame({"grp": grp}).to_parquet(os.path.join(work, f"endo_{key}_grp.parquet"))
        C = np.load(cpath).astype(np.float32)
        H = np.load(hpath).astype(np.float32)
        y = np.load(ypath)
        grp = pd.read_parquet(os.path.join(work, f"endo_{key}_grp.parquet")).grp.values

        if not os.path.exists(meta_p):
            # in-distribution sanity: held-out-GROUP OOF, plus plain stratified for the rAPOBEC1 row
            # so it is directly comparable to the published endo_apobec_panel.py number (0.6952)
            oofg = np.zeros(len(y))
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(C, y, grp):
                oofg[te] = predict(fit_model(C, H, y, tr, dev), C[te], H[te], dev)
            res = {"n": int(len(y)), "pos_rate": round(float(y.mean()), 4),
                   "indist_auroc_heldout_group": round(float(roc_auc_score(y, oofg)), 4),
                   "note": ENDO[key]["note"]}
            oofs = np.zeros(len(y))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(C, y):
                oofs[te] = predict(fit_model(C, H, y, tr, dev), C[te], H[te], dev)
            res["indist_auroc_stratified"] = round(float(roc_auc_score(y, oofs)), 4)
            json.dump(res, open(meta_p, "w"), indent=1)
        res = json.load(open(meta_p))
        print(f"[endo:{key}] n={res['n']:,} in-dist AUROC "
              f"group={res['indist_auroc_heldout_group']} strat={res['indist_auroc_stratified']}", flush=True)

        sd = os.path.join(work, f"endo_{key}_full.pt")
        if not os.path.exists(sd):
            net = fit_model(C, H, y, np.arange(len(y)), dev)      # all endo rows, zero-shot from here on
            torch.save(net.state_dict(), sd)
        out[key] = res
    json.dump(out, open(os.path.join(work, "endo_sources.json"), "w"), indent=1)
    return out


def load_endo_models(work, dev):
    nets = {}
    for key in ENDO:
        net = AttnEB().to(dev)
        net.load_state_dict(torch.load(os.path.join(work, f"endo_{key}_full.pt"), map_location=dev))
        net.eval()
        nets[key] = net
    return nets


# ---------------------------------------------------------------------------------------------
# stage: uni (the eleven with per-position feature stores)
# ---------------------------------------------------------------------------------------------
def score_uni(name, nets, work, dev):
    cache = os.path.join(work, f"cell_{name}.json")
    if os.path.exists(cache):
        return json.load(open(cache))
    t0 = time.time()
    family, predfile = UNI[name]
    shards = sorted(glob.glob(os.path.join(ROOT, f"uni_{name}", "meta_*.parquet")))
    assert shards, f"no meta shards for {name}"
    metas, scores, codes = [], {k: [] for k in nets}, []
    for sh in shards:
        m = pd.read_parquet(sh, columns=["gene", "cov_t", "rate_t"])
        C = np.load(sh.replace("meta_", "rnafm_").replace(".parquet", ".npy"),
                    mmap_mode="r")[:, RNAFM_C0:RNAFM_C1]
        H = np.load(sh.replace("meta_", "hand_").replace(".parquet", ".npy"))[:, :93]
        assert len(m) == len(C) == len(H), f"{name}/{sh}: {len(m)}/{len(C)}/{len(H)} misaligned"
        assert H.shape[1] == 93 and C.shape[1] == 640, f"{name}: feature parity broken {C.shape} {H.shape}"
        C = np.ascontiguousarray(C, np.float32)
        H = np.ascontiguousarray(H, np.float32)
        for k, net in nets.items():
            scores[k].append(predict(net, C, H, dev))
        codes.append(kmer5_code(H[:, :84]))
        metas.append(m)
    meta = pd.concat(metas, ignore_index=True)
    n = len(meta)
    scores = {k: np.concatenate(v) for k, v in scores.items()}
    code = np.concatenate(codes)

    dfp = pd.read_parquet(os.path.join(ROOT, predfile))
    assert len(dfp) == n, f"{name}: BE-RNAmap oofpred {len(dfp)} vs meta {n}"
    col = next(c for c in ("oof_pred", "pred", "oofpred", "y_pred") if c in dfp.columns)
    scores["deaminaformer_exo"] = dfp[col].values.astype(np.float32)

    rate = meta.rate_t.values.astype(np.float64)
    cov = meta.cov_t.values.astype(np.float64)
    keep = np.isfinite(rate) & np.isfinite(cov) & (cov > 0) & (rate < HI)
    n_germ = int((np.isfinite(rate) & (rate >= HI)).sum())
    rate, cov, code = rate[keep], cov[keep], code[keep]
    gene = meta.gene.astype(str).values[keep]
    scores = {k: v[keep] for k, v in scores.items()}
    scores["kmer5"] = kmer_oof(code, rate, gene, (rate >= HOT).astype(np.int8))

    cell = {"construct": name, "family": family, "kind": "full_universe",
            "n_rows_raw": int(n), "n_germline_dropped": n_germ, "n": int(len(rate)),
            "global_index": round(float(100.0 * (rate * cov).sum() / cov.sum()), 4),
            "scores": {k: metrics(v, rate, cov) for k, v in scores.items()},
            "secs": round(time.time() - t0)}
    json.dump(cell, open(cache, "w"), indent=1)
    return cell


# ---------------------------------------------------------------------------------------------
# stage: adar
# ---------------------------------------------------------------------------------------------
def adar_rows(name, adar_n):
    """De-duplicated (chrom,pos) join, germline dropped, then the declared uniform subsample."""
    family, predfile, sitesfile = ADAR[name]
    p = pd.read_parquet(os.path.join(XFER, predfile))
    n_pred = len(p)
    p = p.drop_duplicates(subset=["chrom", "pos"])
    s = pd.read_parquet(os.path.join(XFER, sitesfile),
                        columns=["chrom", "pos", "strand", "gene", "cov_t", "rate_t"]
                        ).drop_duplicates(subset=["chrom", "pos"])
    d = p.merge(s, on=["chrom", "pos"], how="inner")
    assert len(d) <= n_pred, f"{name}: join grew rows, {len(d)} > {n_pred}"
    assert not d.duplicated(subset=["chrom", "pos"]).any(), f"{name}: duplicate positions survived"
    n_join = len(d)
    ok = np.isfinite(d.rate_t.values) & np.isfinite(d.cov_t.values) & (d.cov_t.values > 0)
    n_germ = int((d.rate_t.values >= HI).sum())
    d = d[ok & (d.rate_t.values < HI)].reset_index(drop=True)
    n_full = len(d)
    if adar_n and n_full > adar_n:
        idx = np.random.default_rng(SEED).choice(n_full, adar_n, replace=False)
        d = d.iloc[np.sort(idx)].reset_index(drop=True)
    d.attrs = {}
    return d, dict(n_pred_raw=int(n_pred), n_joined=int(n_join), n_germline_dropped=n_germ,
                   n_after_germline=int(n_full), n=int(len(d)),
                   subsampled=bool(adar_n and n_full > adar_n))


def stage_adar_prep(work, adar_n):
    import pysam
    fa = pysam.FastaFile(FASTA)
    for name in ADAR:
        wp = os.path.join(work, f"adar_{name}_rows.parquet")
        if os.path.exists(wp):
            print(f"[adar-prep:{name}] cached", flush=True)
            continue
        d, prov = adar_rows(name, adar_n)
        print(f"[adar-prep:{name}] {prov}", flush=True)
        seqs = windows_from_fasta(d.chrom.values.astype(str), d.pos.values.astype(np.int64),
                                  d.strand.values.astype(str), fa)
        centre = pd.Series([s[WIN] for s in seqs]).value_counts()
        frac_a = centre.get("A", 0) / len(seqs)
        print(f"[adar-prep:{name}] centre base {centre.head(4).to_dict()} (A fraction {frac_a:.4f})",
              flush=True)
        assert frac_a > 0.98, f"{name}: windows are not transcript-oriented (A fraction {frac_a:.4f})"
        d["seq201"] = seqs
        d.to_parquet(wp, index=False)
        json.dump(prov, open(os.path.join(work, f"adar_{name}_prov.json"), "w"), indent=1)
        print(f"[adar-prep:{name}] wrote {wp} ({len(d):,} rows)", flush=True)
    fa.close()


def validate_recode_rnafm(work, n=3000):
    """Cross-check: do windows built here reproduce the pipeline's stored RNA-FM on shared positions?

    uni_RECODE carries rnafm_*.npy produced by featurize_universe.py from the pipeline's own seq201.
    If the windows built here from hg38 are right, the centre pool must agree on the same (chrom,pos).
    """
    rows = pd.read_parquet(os.path.join(work, "adar_RECODE_1393754_rows.parquet"),
                           columns=["chrom", "pos", "seq201"])
    shards = sorted(glob.glob(os.path.join(ROOT, "uni_RECODE", "meta_*.parquet")))[:2]
    ref_meta = pd.concat([pd.read_parquet(s, columns=["chrom", "pos"]) for s in shards],
                         ignore_index=True)
    ref = np.concatenate([np.load(s.replace("meta_", "rnafm_").replace(".parquet", ".npy"),
                                  mmap_mode="r")[:, RNAFM_C0:RNAFM_C1] for s in shards])
    ref_meta["i"] = np.arange(len(ref_meta))
    j = rows.merge(ref_meta, on=["chrom", "pos"], how="inner").drop_duplicates(["chrom", "pos"])
    if len(j) == 0:
        return {"status": "no overlapping positions"}
    j = j.iloc[np.random.default_rng(SEED).choice(len(j), min(n, len(j)), replace=False)]
    mine = rnafm_center(j.seq201.tolist()).astype(np.float32)
    theirs = ref[j.i.values].astype(np.float32)
    cos = float(np.mean(np.sum(mine * theirs, 1) /
                        (np.linalg.norm(mine, axis=1) * np.linalg.norm(theirs, axis=1) + 1e-9)))
    return {"status": "ok", "n_compared": int(len(j)), "mean_cosine": round(cos, 5)}


ADAR_FULL = os.environ.get("ADAR_FULL", os.path.join(DATA_ROOT, "adar5"))


def stage_adar_full(work, nets, dev, feat=None):
    """Score the three ADAR constructs on their FULL universes, not the 1,000,000-row subsample.

    WHY THIS REPLACES THE SUBSAMPLE. The subsample was forced: those universes had no feature
    store, and Vienna folding costs about 47 ms a site. It is not free statistically. The panel
    metric is a coverage-weighted index over the top 0.1%, so a 1M-row universe gives a 1,000-row
    panel, and at that size the index is carried by a handful of high-rate, high-coverage sites.
    Measured against 1,000 random draws, the random floor on those rows has SD 0.26 to 1.73,
    against 0.05 to 0.23 on the eleven full universes: RtABE shows the panel's largest ADAR bar
    at 4.96x and has its SMALLEST margin over the floor. Scoring 5.3M to 5.7M rows gives a panel
    5.3x larger and should roughly halve that SD.

    The features are the ones built for the ablation arms, reused rather than rebuilt:
    rows_<name>.parquet (the row definition, germline already dropped), C_<name>.npy (the RNA-FM
    centre block, 84% to 87% of it gathered from the eleven existing stores because the embedding
    is a function of the 201-nt window) and hand_<name>_*.npy (motif84 + Vienna loop9). Row i
    means the same site in all three by construction.
    """
    feat = feat or ADAR_FULL
    cells = {}
    for name in ADAR:
        cache = os.path.join(work, f"cellfull_{name}.json")
        if os.path.exists(cache):
            cells[name] = json.load(open(cache))
            continue
        rp = os.path.join(feat, f"rows_{name}.parquet")
        cp = os.path.join(feat, f"C_{name}.npy")
        hs = sorted(glob.glob(os.path.join(feat, f"hand_{name}_*.npy")))
        if not (os.path.exists(rp) and os.path.exists(cp) and hs):
            print(f"[adar-full:{name}] UNAVAILABLE: need rows/C/hand in {feat}", flush=True)
            continue
        t0 = time.time()
        d = pd.read_parquet(rp)
        C = np.load(cp, mmap_mode="r")                 # 7.3 GB fp16: never materialised as f32
        H = np.concatenate([np.asarray(np.load(h, mmap_mode="r"), np.float32) for h in hs])
        assert len(C) == len(d), f"{name}: C {len(C)} vs rows {len(d)}"
        assert len(H) == len(d), f"{name}: hand shards {len(H)} vs rows {len(d)}"
        assert C.shape[1] == 640 and H.shape[1] == 93, f"{name}: feature parity broken"
        rate = d.rate_t.values.astype(np.float64)
        cov = d.cov_t.values.astype(np.float64)
        gene = d.gene.astype(str).values
        y = (rate >= HOT).astype(np.int8)
        scores = {k: predict(net, C, H, dev) for k, net in nets.items()}
        # all three real rows files carry oof_pred (rows_for merges the prediction in), but a
        # missing column should cost the BE-RNAmap reference on this row, not the whole
        # construct: the endogenous transfer numbers this stage exists for do not depend on it.
        col = next((c for c in ("oof_pred", "pred", "oofpred") if c in d.columns), None)
        if col is None:
            print(f"[adar-full:{name}] no BE-RNAmap column in rows file, skipping that arm",
                  flush=True)
        else:
            scores["deaminaformer_exo"] = d[col].values.astype(np.float32)
        scores["kmer5"] = kmer_oof(kmer5_code(H[:, :84]), rate, gene, y)
        cell = {"construct": name, "family": ADAR[name][0], "kind": "full_universe",
                "n": int(len(rate)),
                "global_index": round(float(100.0 * (rate * cov).sum() / cov.sum()), 4),
                "scores": {k: metrics(v, rate, cov) for k, v in scores.items()},
                "secs": round(time.time() - t0)}
        json.dump(cell, open(cache, "w"), indent=1)
        cells[name] = cell
        print(json.dumps({"construct": name, "n": cell["n"], "kind": "full_universe",
                          **{k: v["enr"]["0.1"] for k, v in cell["scores"].items()}}), flush=True)
    return cells


def stage_adar_score(work, nets, dev):
    cells = {}
    for name in ADAR:
        cache = os.path.join(work, f"cell_{name}.json")
        if os.path.exists(cache):
            cells[name] = json.load(open(cache))
            continue
        t0 = time.time()
        family = ADAR[name][0]
        d = pd.read_parquet(os.path.join(work, f"adar_{name}_rows.parquet"))
        loopp = os.path.join(work, f"loop9_{name}.npy")
        if not os.path.exists(loopp):
            print(f"[adar-score:{name}] UNAVAILABLE: {loopp} missing "
                  f"(run endo_panel14_fold.py on a CPU box first)", flush=True)
            continue
        loop = np.load(loopp).astype(np.float32)
        assert len(loop) == len(d) and loop.shape[1] == 9, f"{name}: loop9 {loop.shape} vs {len(d)} rows"
        cpath = os.path.join(work, f"adar_{name}_C.npy")
        hpath = os.path.join(work, f"adar_{name}_H.npy")
        if not os.path.exists(hpath):
            seqs = d.seq201.astype(str).tolist()
            H = np.zeros((len(seqs), 93), np.float32)
            for i, s in enumerate(seqs):
                H[i, :84] = motif84(s)
            H[:, 84:] = loop
            np.save(hpath, H)
        if not os.path.exists(cpath):
            np.save(cpath, rnafm_center(d.seq201.astype(str).tolist()))
        C = np.load(cpath).astype(np.float32)
        H = np.load(hpath).astype(np.float32)
        assert C.shape[1] == 640 and H.shape[1] == 93, f"{name}: feature parity broken"

        rate = d.rate_t.values.astype(np.float64)
        cov = d.cov_t.values.astype(np.float64)
        gene = d.gene.astype(str).values
        y = (rate >= HOT).astype(np.int8)
        scores = {k: predict(net, C, H, dev) for k, net in nets.items()}
        scores["deaminaformer_exo"] = d.oof_pred.values.astype(np.float32)
        scores["kmer5"] = kmer_oof(kmer5_code(H[:, :84]), rate, gene, y)

        prov = json.load(open(os.path.join(work, f"adar_{name}_prov.json")))
        cell = {"construct": name, "family": family,
                "kind": "subsample" if prov["subsampled"] else "full_universe",
                "n_rows_raw": prov["n_joined"], "n_germline_dropped": prov["n_germline_dropped"],
                "n_after_germline": prov["n_after_germline"], "n": int(len(rate)),
                "global_index": round(float(100.0 * (rate * cov).sum() / cov.sum()), 4),
                "scores": {k: metrics(v, rate, cov) for k, v in scores.items()},
                "secs": round(time.time() - t0)}
        json.dump(cell, open(cache, "w"), indent=1)
        cells[name] = cell
    return cells


# ---------------------------------------------------------------------------------------------
def stage_collect(work, out_path, adar_n):
    cells, missing = {}, []
    for name in ORDER:
        # cellfull_ beats cell_ whenever both exist. They differ only for the three ADAR rows,
        # where cell_ is the 1,000,000-row subsample that was forced before those universes had a
        # feature store and cellfull_ is the 5.3M to 5.7M row score on every site. Preferring the
        # subsample here would qualify the ADAR rows with a panel 5.3x smaller than the floors in
        # endo_floors.json are computed on, which is the one mismatch this file must not have.
        full = os.path.join(work, f"cellfull_{name}.json")
        p = full if os.path.exists(full) else os.path.join(work, f"cell_{name}.json")
        if os.path.exists(p):
            cells[name] = json.load(open(p))
        else:
            missing.append(name)
    endo_meta = json.load(open(os.path.join(work, "endo_sources.json"))) \
        if os.path.exists(os.path.join(work, "endo_sources.json")) else {}
    vpath = os.path.join(work, "validate_recode.json")
    res = {
        "what": "endogenous-trained BE-RNAmap-small scored zero-shot on all fourteen base-editor "
                "off-target universes, against two references on the same rows",
        "protocol": {
            "architecture": "BE-RNAmap-small (AttnEB): edited-base RNA-FM 640 (cols 1920:2560 of "
                            "the stored multipool) + hand 93 (motif84 | Vienna loop9), 2-layer "
                            "transformer with a CLS head, BCE, 40 epochs, lr 2e-3, seed 0; identical "
                            "for both endo sources",
            "zero_shot": "each endo model is fit on endogenous sites only and applied to the target "
                         "universe with no fitting on the target",
            "rows_11": "all meta shards of uni_<name>, germline rate_t >= 0.9 dropped, non-finite or "
                       "zero-coverage rows dropped",
            "rows_adar": f"de-duplicated (chrom,pos) join of the sites table to the prediction, "
                         f"germline dropped, then a uniform random subsample of {adar_n:,} rows "
                         f"(seed 0) because the ADAR universes carry no feature store and Vienna "
                         f"folding costs 47 ms per site; both references recomputed on those rows",
            "enrichment": "coverage-weighted editing index of the top K% by score divided by the "
                          "index over all the same rows (arms_matched.metrics, widened to a K grid)",
            "auroc": "positives at rate_t >= 0.01",
            "spearman": "among positives only",
            "references": {"deaminaformer_exo": "the construct's in-distribution BE-RNAmap "
                                                "out-of-fold prediction, as shipped in the manuscript",
                           "kmer5": "5-mer table (positions -2..+2), mean observed rate, fit "
                                    "out-of-fold on gene-disjoint folds"},
            "K_grid_percent": [k * 100 for k in KS],
        },
        "endo_sources": endo_meta,
        "families": {n: (UNI[n][0] if n in UNI else ADAR[n][0]) for n in ORDER},
        "cells": cells,
        "unavailable": missing,
    }
    if os.path.exists(vpath):
        res["validation_window_build"] = json.load(open(vpath))
    json.dump(res, open(out_path, "w"), indent=1)
    print(f"wrote {out_path} ({len(cells)}/{len(ORDER)} constructs)", flush=True)
    print_matrix(res)
    return res


def print_matrix(res):
    rows = ["endo_rAPOBEC1", "endo_ADAR", "kmer5", "deaminaformer_exo"]
    print("\n" + "=" * 112)
    print(f"{'construct':<24}{'family':<10}{'n':>10}  " + "  ".join(f"{r:>17}" for r in rows))
    print(f"{'':<24}{'':<10}{'':>10}  " + "  ".join(f"{'enr@0.1% / AUROC':>17}" for _ in rows))
    print("-" * 112)
    for name in ORDER:
        c = res["cells"].get(name)
        if not c:
            print(f"{name:<24}{res['families'][name]:<10}{'UNAVAILABLE':>10}")
            continue
        cl = []
        for r in rows:
            s = c["scores"].get(r)
            cl.append(f"{s['enr']['0.1']:>8.2f} / {s['auroc']:.3f}" if s else f"{'-':>17}")
        print(f"{name:<24}{c['family']:<10}{c['n']:>10,}  " + "  ".join(f"{x:>17}" for x in cl))
    print("=" * 112)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="endo,uni,adar-prep,adar-score,collect")
    ap.add_argument("--work", default=os.path.join(DATA_ROOT, "endo14"))
    ap.add_argument("--out", default=os.path.join(DATA_ROOT, "endo_panel14.json"))
    ap.add_argument("--adar-n", type=int, default=1000000)
    ap.add_argument("--only", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    stages = a.stage.split(",")
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if "endo" in stages:
        stage_endo(a.work, a.device)
    nets = (load_endo_models(a.work, a.device)
            if {"uni", "adar-score", "adar-full"} & set(stages) else {})

    if "uni" in stages:
        for name in (a.only.split(",") if a.only else list(UNI)):
            if name not in UNI:
                continue
            try:
                c = score_uni(name, nets, a.work, a.device)
                print(json.dumps({"construct": name, "n": c["n"],
                                  **{k: v["enr"]["0.1"] for k, v in c["scores"].items()}}), flush=True)
            except Exception as e:
                print(json.dumps({"construct": name, "ERROR": repr(e)}), flush=True)
    if "adar-prep" in stages:
        stage_adar_prep(a.work, a.adar_n)
        vp = os.path.join(a.work, "validate_recode.json")
        if not os.path.exists(vp):
            try:
                v = validate_recode_rnafm(a.work)
                json.dump(v, open(vp, "w"), indent=1)
                print(f"[validate] window build vs stored RNA-FM: {v}", flush=True)
            except Exception as e:
                print(f"[validate] FAILED: {e!r}", flush=True)
    if "adar-full" in stages:
        stage_adar_full(a.work, nets, a.device)
    if "adar-score" in stages:
        for name, c in stage_adar_score(a.work, nets, a.device).items():
            print(json.dumps({"construct": name, "n": c["n"],
                              **{k: v["enr"]["0.1"] for k, v in c["scores"].items()}}), flush=True)
    if "collect" in stages:
        stage_collect(a.work, a.out, a.adar_n)


if __name__ == "__main__":
    main()
