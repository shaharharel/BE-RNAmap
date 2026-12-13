import pandas as pd, numpy as np, glob, json
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import rankdata
np.random.seed(0)
m=pd.concat([pd.read_parquet(f,columns=["chrom","pos","gene","cov_t","rate_t"]) for f in sorted(glob.glob("/tmp/meta_CBE/meta_*.parquet"))],ignore_index=True)
H=np.concatenate([np.load(f)[:,:84] for f in sorted(glob.glob("/tmp/hand_CBE/hand_*.npy"))]).astype(np.float32)
assert len(H)==len(m)
m["rnafm"]=pd.read_parquet("out/ablate_CBE_rnafm_pred.parquet")["oof"].values
m["struct"]=pd.read_parquet("out/ablate_CBE_struct_pred.parquet")["oof"].values
# full-universe PWM + kmer OOF (same protocol)
rate_f=m.rate_t.values.astype(float); yb=(rate_f>0.01).astype(int); genes=m.gene.values
def kmerf(H):
    seq=H.reshape(-1,21,4).argmax(2);n=len(seq);F=np.zeros((n,64),np.float32)
    for j in range(19): np.add.at(F,(np.arange(n),seq[:,j]*16+seq[:,j+1]*4+seq[:,j+2]),1.0)
    return F
KM=kmerf(H); pwm=np.zeros(len(m)); km=np.zeros(len(m))
for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=0).split(H,yb,genes):
    Xp=H[tr][yb[tr]==1].reshape(-1,21,4).mean(0)+1e-6; Xb=H[tr].reshape(-1,21,4).mean(0)+1e-6
    pwm[te]=H[te]@np.log(Xp/Xb).reshape(-1)
    km[te]=LogisticRegression(max_iter=200).fit(KM[tr],yb[tr]).predict_proba(KM[te])[:,1]
m["PWM"]=pwm; m["kmer"]=km
dp=pd.read_parquet("out/uni_PRJNA498063_attn2L_logmse_oofpred.parquet")
m=m.merge(dp.rename(columns={"oof_pred":"DF"}),on=["chrom","pos"],how="inner")
# restrict to stop
stop=pd.read_csv("/tmp/stop.csv"); stop=stop[stop.cov_t.notna()]
skey=set(stop.chrom.astype(str)+":"+stop.pos.astype(int).astype(str))
key=(m.chrom.astype(str)+":"+m.pos.astype(int).astype(str)).values
s=m[np.array([k in skey for k in key])].reset_index(drop=True)
rate=s.rate_t.values.astype(float); cov=s.cov_t.values.astype(float); ed=rate*cov; y=(rate>0.01).astype(int)
gc=pd.factorize(s.gene.values)[0]; G=int(gc.max()+1); N=len(s)
def enr(sc,K=0.001): k=int(len(sc)*K); i=np.argsort(-sc)[:k]; return (100*ed[i].sum()/cov[i].sum())/(100*ed.sum()/cov.sum())
def bur(sc,K=0.01): k=int(len(sc)*K); return ed[np.argsort(-sc)[:k]].sum()/ed.sum()
def csp(sc): mm=rate>0.01; return float(np.corrcoef(rankdata(sc[mm]),rankdata(rate[mm]))[0,1])
ARMS=["struct","kmer","PWM","rnafm","DF"]; res={}
for a in ARMS:
    sc=s[a].values.astype(float)
    res[a]=dict(enr=round(enr(sc),2),bur=round(bur(sc)*100,1),sp=round(csp(sc),3),auroc=round(roc_auc_score(y,sc),3),auprc=round(average_precision_score(y,sc),3))
    print(f"{a}: enr={res[a]['enr']}x bur={res[a]['bur']}% SP+={res[a]['sp']} AUROC={res[a]['auroc']} AUPRC={res[a]['auprc']}")
# significance: DF vs best other arm, per metric, paired gene-block bootstrap
so=np.argsort(gc,kind="stable"); bnd=np.searchsorted(gc[so],np.arange(G+1)); ibg=[so[bnd[g]:bnd[g+1]] for g in range(G)]
best={m2:max([a for a in ARMS if a!="DF"],key=lambda a:res[a][m2]) for m2 in ["enr","bur","sp","auroc","auprc"]}
scDF={a:s[a].values.astype(float) for a in ARMS}
def metric(nm,sc,ii):
    if nm=="enr": k=int(len(ii)*0.001); j=ii[np.argsort(-sc[ii])[:k]]; return (100*ed[j].sum()/cov[j].sum())/(100*ed[ii].sum()/cov[ii].sum())
    if nm=="bur": k=int(len(ii)*0.01); return ed[ii[np.argsort(-sc[ii])[:k]]].sum()/ed[ii].sum()
    if nm=="auroc": yy=y[ii]; return 0.5 if yy.min()==yy.max() else roc_auc_score(yy,sc[ii])
    if nm=="auprc": yy=y[ii]; return average_precision_score(yy,sc[ii]) if yy.sum()>0 else 0.0
    mm=rate[ii]>0.01; return 0.0 if mm.sum()<5 else float(np.corrcoef(rankdata(sc[ii][mm]),rankdata(rate[ii][mm]))[0,1])
B=300; sig={}
for nm in ["enr","bur","auroc","auprc","sp"]:
    b=best[nm]; diffs=np.empty(B)
    for i in range(B):
        ii=np.concatenate([ibg[g] for g in np.random.randint(0,G,G)])
        diffs[i]=metric(nm,scDF["DF"],ii)-metric(nm,scDF[b],ii)
    sig[nm]=dict(best=b,p=round(float((diffs<=0).mean()),4)); print(f"DF vs {b} on {nm}: p={sig[nm]['p']}")
json.dump({"metrics":res,"sig":sig,"n":N},open("out/stop_table5_full.json","w"),indent=1)
print("DONE n=",N)
