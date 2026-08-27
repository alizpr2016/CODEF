"""Final table values with the coverage-scaled codec weight."""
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

rng=np.random.default_rng(0)
for name,load in (("Ped2",ped2),("ShanghaiTech",shtech)):
    lab,clip,vlm,mv,re_=load()
    cov=float((mv>0).mean())
    V0=rank01(vlm); V=rank01(smooth(vlm,clip,WIN))
    B=rank01(smooth(mv,clip,WIN))
    rs=smooth(re_,clip,WIN)
    ws, wr = 0.5*cov, 0.25*cov
    fi=(0.75*V+ws*B+wr*rank01(rs))/(0.75+ws+wr)
    ft=(0.75*V+ws*B+wr*rank_pc(rs,clip))/(0.75+ws+wr)
    print(f"\n=== {name} ===   coverage c = {cov:.3f}  ->  w_s={ws:.3f}, w_r={wr:.3f}")
    print(f"  VLM raw                {auc(lab,V0):.4f}")
    print(f"  VLM + smoothing        {auc(lab,V):.4f}")
    print(f"  speed alone            {auc(lab,mv):.4f}")
    print(f"  residual alone         {auc(lab,re_):.4f}")
    print(f"  SLiCE inductive        {auc(lab,fi):.4f}")
    print(f"  SLiCE transductive     {auc(lab,ft):.4f}")
    cl=np.unique(clip)
    for tag,f in (("ind",fi),("tr",ft)):
        bs=[]
        for _ in range(1000):
            pick=rng.choice(cl,size=len(cl),replace=True)
            idx=np.concatenate([np.where(clip==c)[0] for c in pick])
            v=auc(lab[idx],f[idx])
            if np.isfinite(v): bs.append(v)
        lo,hi=np.percentile(bs,[2.5,97.5])
        print(f"    CI {tag}: [{lo:.4f}, {hi:.4f}]")
