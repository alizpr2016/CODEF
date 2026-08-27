"""Why does fusion add 0.031 on Ped2 but 0.005 on ShanghaiTech?
Fusion can only pay when the two branches are wrong on DIFFERENT frames."""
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
    return lab,clip,vlm,mv
def shtech():
    segs=sorted(json.load(open(f"{H}/ds/shtech/segments.json")),
                key=lambda s:s["source_start_global_gt"])
    gt=[int(float(r["label"])) for r in csv.DictReader(open(f"{H}/ds/shtech/ground_truth.csv"))]
    vj=json.load(open(f"{H}/shtech_vlm.json"))["image"]
    vmap=dict(zip(vj["keys"], vj["scores"]))
    mv=[];sc=[];lab=[];clip=[]
    for s in segs:
        f=f"{H}/ds/shtech/feat/clip%03d.npz"%s["clip_index"]
        if not os.path.exists(f): continue
        d=np.load(f); p=d["mv_p95"]
        for i in range(min(s["count"],len(p))):
            k=f"{s['clip_index']}:{i}"
            if k not in vmap: continue
            mv.append(float(p[i])); sc.append(vmap[k])
            lab.append(gt[s["source_start_global_gt"]+i]); clip.append(s["clip_index"])
    return np.array(lab),np.array(clip),np.array(sc),np.array(mv)

for name,load in (("Ped2",ped2),("ShanghaiTech",shtech)):
    lab,clip,vlm,mv=load()
    V=rank01(smooth(vlm,clip,WIN)); M=rank01(smooth(mv,clip,WIN))
    print(f"\n=== {name} ===  frames={len(lab)}  anomalous={100*lab.mean():.1f}%")
    print(f"  VLM {auc(lab,V):.4f}   speed {auc(lab,M):.4f}   "
          f"0.6*V+0.4*M {auc(lab,0.6*V+0.4*M):.4f}")
    print(f"  rank correlation between branches: {np.corrcoef(V,M)[0,1]:+.3f}")
    # where is the codec branch useful?  restrict to frames the VLM is unsure about
    unc = (V>np.percentile(V,35))&(V<np.percentile(V,65))
    print(f"  speed AUC on the VLM's uncertain middle band: {auc(lab[unc],M[unc]):.4f} "
          f"(n={unc.sum()})")
    # of the anomalous frames the VLM ranks low, does the codec rank them high?
    miss = (lab==1)&(V<np.median(V))
    hit_by_codec = (M[miss]>np.median(M)).mean() if miss.sum() else float("nan")
    print(f"  anomalous frames the VLM ranks below median: {miss.sum()} "
          f"({100*miss.sum()/max((lab==1).sum(),1):.1f}% of anomalies); "
          f"codec ranks {100*hit_by_codec:.1f}% of them above its own median")
    # how concentrated is motion?  share of frame moving
    print(f"  median speed statistic on normal vs anomalous frames: "
          f"{np.median(mv[lab==0]):.2f} / {np.median(mv[lab==1]):.2f}  "
          f"(ratio {np.median(mv[lab==1])/max(np.median(mv[lab==0]),1e-6):.2f})")
