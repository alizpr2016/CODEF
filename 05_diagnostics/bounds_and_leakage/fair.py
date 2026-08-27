"""Is the fusion actually paying, once the baseline gets the same smoothing?
Table V compares a RAW VLM score against a SMOOTHED fused score, which credits
smoothing to fusion. This puts every variant on the same footing."""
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

def ped2():
    vj=json.load(open(f"{H}/clean_s2.0.json"))["image"]
    keys=vj["keys"]; lab=np.array(vj["labels"]); vlm=np.array(vj["scores"])
    clip=np.array([int(k.split(":")[0]) for k in keys])
    cues=json.load(open(f"{H}/cues_qp27.json"))
    mv=np.array([cues[k]["stats"]["p95"] for k in keys])
    return lab,clip,vlm,mv,np.load(f"{H}/resi_qp27.npy")
def shtech():
    segs=sorted(json.load(open(f"{H}/ds/shtech/segments.json")),
                key=lambda s:s["source_start_global_gt"])
    gt=[int(float(r["label"])) for r in csv.DictReader(open(f"{H}/ds/shtech/ground_truth.csv"))]
    vmap=dict(zip(*[json.load(open(f"{H}/shtech_vlm.json"))["image"][k] for k in ("keys","scores")]))
    mv=[];re_=[];sc=[];lab=[];clip=[]
    for s in segs:
        f=f"{H}/ds/shtech/feat/clip%03d.npz"%s["clip_index"]
        if not os.path.exists(f): continue
        d=np.load(f); p=d["mv_p95"]; r=d["resi_sum"]
        for i in range(min(s["count"],len(p))):
            k=f"{s['clip_index']}:{i}"
            if k not in vmap: continue
            mv.append(float(p[i])); re_.append(float(r[i])); sc.append(vmap[k])
            lab.append(gt[s["source_start_global_gt"]+i]); clip.append(s["clip_index"])
    return (np.array(lab),np.array(clip),np.array(sc),np.array(mv),np.array(re_))

for name,load in (("Ped2",ped2),("ShanghaiTech",shtech)):
    lab,clip,vlm,mv,re_=load()
    V0=rank01(vlm); V=rank01(smooth(vlm,clip,WIN))
    B=rank01(smooth(mv,clip,WIN)); C=rank_pc(smooth(re_,clip,WIN),clip)
    fused=(0.75*V+0.5*B+0.25*C)/1.5
    print(f"\n=== {name} ===")
    print(f"  VLM raw                          {auc(lab,V0):.4f}   <- what Table V calls 'VLM alone'")
    print(f"  VLM + clip smoothing only        {auc(lab,V):.4f}   <- the honest baseline")
    print(f"  SLiCE (frozen weights)           {auc(lab,fused):.4f}")
    print(f"  --> fusion vs smoothed baseline  {auc(lab,fused)-auc(lab,V):+.4f}")
    best=max(((auc(lab,(1-w)*V+w*B),w) for w in np.arange(0.0,0.65,0.05)))
    print(f"  best speed-only weight {best[1]:.2f} -> {best[0]:.4f} "
          f"({best[0]-auc(lab,V):+.4f} vs smoothed baseline)")
