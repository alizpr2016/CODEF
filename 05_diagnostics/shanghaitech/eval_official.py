"""The official 107-video one-class ShanghaiTech split, under the frozen configuration."""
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

B=f"{H}/ds/shtech_official"
segs=sorted(json.load(open(f"{B}/segments.json")), key=lambda s:s["source_start_global_gt"])
gt=[int(float(r["label"])) for r in csv.DictReader(open(f"{B}/ground_truth.csv"))]
vmap=dict(zip(*[json.load(open(f"{H}/shofficial_vlm.json"))["image"][k] for k in ("keys","scores")]))
mv=[];re_=[];sc=[];lab=[];clip=[]
for s in segs:
    f=f"{B}/feat/clip%03d.npz"%s["clip_index"]
    if not os.path.exists(f): continue
    d=np.load(f); p=d["mv_p95"]; r=d["resi_sum"]
    for i in range(min(s["count"],len(p))):
        k=f"{s['clip_index']}:{i}"
        if k not in vmap: continue
        mv.append(float(p[i])); re_.append(float(r[i])); sc.append(vmap[k])
        lab.append(gt[s["source_start_global_gt"]+i]); clip.append(s["clip_index"])
mv=np.array(mv); re_=np.array(re_); sc=np.array(sc); lab=np.array(lab); clip=np.array(clip)
print(f"=== ShanghaiTech, official 107-video one-class split ===")
print(f"frames={len(lab)}  anomalous={int(lab.sum())} ({100*lab.mean():.1f}%)  "
      f"clips={len(set(clip.tolist()))}")
V=rank01(smooth(sc,clip,WIN)); Bm=rank01(smooth(mv,clip,WIN))
C=rank_pc(smooth(re_,clip,WIN),clip)
cov=float((mv>0).mean())
ws,wr=0.5*cov,0.25*cov
rows=[("VLM raw",sc),("VLM + clip smoothing",V),("block speed alone",mv),
      ("PARSE frozen weights",(0.75*V+0.5*Bm+0.25*C)/1.5),
      (f"PARSE coverage-scaled (cov={cov:.2f})",(0.75*V+ws*Bm+wr*C)/(0.75+ws+wr))]
print(f"\n{'signal':<38}{'AUC':>9}{'AP':>9}")
for t,s_ in rows: print(f"  {t:<36}{auc(lab,s_):>9.4f}{ap(lab,s_):>9.4f}")
rng=np.random.default_rng(0); cl=np.unique(clip)
best=max(rows[3:],key=lambda t:auc(lab,t[1]))
bs=[]
for _ in range(1000):
    pick=rng.choice(cl,size=len(cl),replace=True)
    idx=np.concatenate([np.where(clip==c)[0] for c in pick])
    v=auc(lab[idx],best[1][idx])
    if np.isfinite(v): bs.append(v)
lo,hi=np.percentile(bs,[2.5,97.5])
print(f"\n  best fused = {best[0]}: {auc(lab,best[1]):.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
print(f"  reference points on this split: AnomalyRuler 0.852, AI-VAD 0.859")
