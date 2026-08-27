"""Clip-bootstrap confidence interval for the final fused detector."""
import json, os
import numpy as np
H = os.path.expanduser("~")
rng = np.random.default_rng(0)

def auc(lab, sc):
    lab=np.asarray(lab,int); sc=np.asarray(sc,float)
    npos,nneg=int((lab==1).sum()),int((lab==0).sum())
    if npos==0 or nneg==0: return np.nan
    o=np.argsort(sc,kind="mergesort"); r=np.empty(len(sc)); ss=sc[o]; i=0
    while i<len(ss):
        j=i
        while j+1<len(ss) and ss[j+1]==ss[i]: j+=1
        r[o[i:j+1]]=0.5*(i+j)+1.0; i=j+1
    return (r[lab==1].sum()-npos*(npos+1)/2.0)/(npos*nneg)
def rank01(x):
    x=np.asarray(x,float); o=np.argsort(x,kind="mergesort")
    r=np.empty(len(x)); r[o]=np.arange(len(x)); return r/max(len(x)-1,1)
def rank_pc(x, c):
    out=np.zeros(len(x))
    for k in np.unique(c): m=c==k; out[m]=rank01(np.asarray(x)[m])
    return out
def smooth(x,c,w):
    if w<=1: return np.asarray(x,float)
    x=np.asarray(x,float); out=x.copy()
    for k in np.unique(c):
        idx=np.where(c==k)[0]; v=x[idx]; p=w//2
        out[idx]=np.convolve(np.pad(v,(p,p),mode="edge"),np.ones(w)/w,mode="valid")[:len(v)]
    return out

vlmj=json.load(open(f"{H}/clean_s2.0.json"))["image"]
cues=json.load(open(f"{H}/cues_qp27.json"))
d=np.load(f"{H}/resi_feats_qp27.npy", allow_pickle=True).item()
keys=vlmj["keys"]; lab=np.array(vlmj["labels"])
clip=np.array([int(k.split(":")[0]) for k in keys])
vlm=np.array(vlmj["scores"]); mv=np.array([cues[k]["stats"]["p95"] for k in keys])
resi=d["X"][:, d["keys"].index("resi_sum")]

def fuse(win, w_vlm, w_mv, w_re, pc_resi):
    a=rank01(smooth(vlm,clip,win)); b=rank01(smooth(mv,clip,win))
    r=smooth(resi,clip,win); r=rank_pc(r,clip) if pc_resi else rank01(r)
    return (w_vlm*a + w_mv*b + w_re*r)/(w_vlm+w_mv+w_re)

CFG = [("transductive resi (win 15, 0.75/0.5/0.25)", dict(win=15,w_vlm=0.75,w_mv=0.5,w_re=0.25,pc_resi=True)),
       ("inductive     (win 21, 1.0/0.5/0.25)",      dict(win=21,w_vlm=1.0,w_mv=0.5,w_re=0.25,pc_resi=False))]
clips=np.unique(clip)
for name,cfg in CFG:
    f=fuse(**cfg); point=auc(lab,f)
    boots=[]
    for _ in range(2000):
        pick=rng.choice(clips,size=len(clips),replace=True)
        idx=np.concatenate([np.where(clip==c)[0] for c in pick])
        v=auc(lab[idx],f[idx])
        if np.isfinite(v): boots.append(v)
    lo,hi=np.percentile(boots,[2.5,97.5])
    p995=float(np.mean(np.array(boots)>=0.995))
    print(f"{name}")
    print(f"   pooled AUC = {point:.4f}   95% clip-bootstrap CI = [{lo:.4f}, {hi:.4f}]")
    print(f"   P(AUC >= 0.995) under clip resampling = {p995:.2f}")
