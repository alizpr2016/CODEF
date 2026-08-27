"""ShanghaiTech-199: the task-specific prompt against the simpler one, on
exactly the frames the simpler run covered."""
import csv, json, os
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
def ap(lab, sc):
    lab=np.asarray(lab,int); sc=np.asarray(sc,float)
    o=np.argsort(-sc,kind="mergesort"); l=lab[o]
    tp=np.cumsum(l); fp=np.cumsum(1-l)
    prec=tp/np.maximum(tp+fp,1); rec=tp/max(l.sum(),1)
    return float(np.sum(np.diff(np.concatenate([[0],rec]))*prec))
def rank01(x):
    x=np.asarray(x,float); o=np.argsort(x,kind="mergesort")
    r=np.empty(len(x)); r[o]=np.arange(len(x)); return r/max(len(x)-1,1)
def smooth(x,c,w):
    if w<=1: return np.asarray(x,float)
    x=np.asarray(x,float); out=x.copy()
    for k in np.unique(c):
        i=np.where(c==k)[0]; v=x[i]; p=w//2
        out[i]=np.convolve(np.pad(v,(p,p),mode="edge"),np.ones(w)/w,mode="valid")[:len(v)]
    return out

gen=json.load(open(f"{H}/sh199_generic.json"))["image"]
full=json.load(open(f"{H}/shtech_vlm.json"))["image"]
fmap=dict(zip(full["keys"], full["scores"]))
keys=gen["keys"]; lab=np.array(gen["labels"])
clip=np.array([int(k.split(":")[0]) for k in keys])
g=np.array(gen["scores"])
p=np.array([fmap.get(k, np.nan) for k in keys])
ok=np.isfinite(p)
print(f"frames compared: {ok.sum()} of {len(keys)}   anomalous {int(lab[ok].sum())} "
      f"({100*lab[ok].mean():.1f}%)")
print(f"\n{'prompt':<22}{'raw AUC':>9}{'raw AP':>9}{'+smooth AUC':>13}{'+smooth AP':>12}")
for tag,v in (("task-specific (ped2)",p[ok]),("generic (simpler)",g[ok])):
    s=smooth(v,clip[ok],WIN)
    print(f"{tag:<22}{auc(lab[ok],v):>9.4f}{ap(lab[ok],v):>9.4f}"
          f"{auc(lab[ok],s):>13.4f}{ap(lab[ok],s):>12.4f}")
