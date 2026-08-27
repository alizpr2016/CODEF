"""Does normalising by reference distance recover what re-encoding recovers?"""
import json, os
import numpy as np
H=os.path.expanduser("~"); WIN=15
def auc(lab, sc):
    lab=np.asarray(lab,int); sc=np.asarray(sc,float)
    npos,nneg=int((lab==1).sum()),int((lab==0).sum())
    if npos==0 or nneg==0: return float("nan")
    o=np.argsort(sc,kind="mergesort"); r=np.empty(len(sc)); ss=sc[o]; i=0
    while i<len(ss):
        j=i
        while j+1<len(ss) and ss[j+1]==ss[i]: j+=1
        r[o[i:j+1]]=0.5*(i+j)+1.0; i=j+1
    return (r[lab==1].sum()-npos*(npos+1)/2.0)/(npos*nneg)
def rank01(x):
    x=np.asarray(x,float); o=np.argsort(x,kind="mergesort")
    r=np.empty(len(x)); r[o]=np.arange(len(x)); return r/max(len(x)-1,1)
def rank_pc(x,c):
    out=np.zeros(len(x))
    for k in np.unique(c): m=c==k; out[m]=rank01(np.asarray(x)[m])
    return out
def smooth(x,c,w):
    if w<=1: return np.asarray(x,float)
    x=np.asarray(x,float); out=x.copy()
    for k in np.unique(c):
        i=np.where(c==k)[0]; v=x[i]; p=w//2
        out[i]=np.convolve(np.pad(v,(p,p),mode="edge"),np.ones(w)/w,mode="valid")[:len(v)]
    return out

vj=json.load(open(f"{H}/clean_s2.0.json"))["image"]
keys=vj["keys"]; lab=np.array(vj["labels"]); vlm=np.array(vj["scores"])
clip=np.array([int(k.split(":")[0]) for k in keys])
re_=np.load(f"{H}/resi_qp27.npy")
cues=json.load(open(f"{H}/cues_qp27.json"))
V=rank01(smooth(vlm,clip,WIN)); C=rank_pc(smooth(re_,clip,WIN),clip)

def fuse(mv):
    cov=float((mv>0).mean()); ws,wr=0.5*cov,0.25*cov
    B=rank01(smooth(mv,clip,WIN))
    return (0.75*V+ws*B+wr*C)/(0.75+ws+wr), cov

rows=[]
lowd=np.array([cues[k]["stats"]["p95"] for k in keys])
for tag,src in (("default GOP, raw |v|",       f"{H}/p95_hierB_raw.npy"),
                ("default GOP, /POC distance", f"{H}/p95_hierB_norm.npy")):
    d=np.load(src, allow_pickle=True).item()
    mv=np.array([d.get(k,0.0) for k in keys])
    f,cov=fuse(mv)
    rows.append((tag,auc(lab,mv),cov,auc(lab,f)))
f,cov=fuse(lowd)
rows.append(("low-delay P re-encode",auc(lab,lowd),cov,auc(lab,f)))
print(f"{'configuration':<30}{'s95 alone':>11}{'coverage':>10}{'CoDEF':>9}")
for t,a,c,fz in rows:
    print(f"{t:<30}{a:>11.4f}{c:>10.3f}{fz:>9.4f}")
print(f"\nVLM + smoothing alone = {auc(lab,V):.4f}")
