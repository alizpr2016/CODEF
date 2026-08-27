"""A weight rule that needs no labels.

The frozen weight is right for Ped2 and far too high for ShanghaiTech. The
difference is visible without labels: on Ped2 the speed statistic has an opinion
on essentially every frame, on ShanghaiTech it is exactly zero on more than half
of them. Scaling the weight by how often the statistic actually speaks is
computable from the bitstream alone."""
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

print(f"{'dataset':<14}{'speaks%':>9}{'w_frozen':>10}{'w_rule':>8}{'w_oracle':>10}"
      f"{'smoothVLM':>11}{'frozen':>9}{'rule':>9}{'oracle':>9}")
for name,load in (("Ped2",ped2),("ShanghaiTech",shtech)):
    lab,clip,vlm,mv,re_=load()
    V=rank01(smooth(vlm,clip,WIN)); B=rank01(smooth(mv,clip,WIN))
    C=rank_pc(smooth(re_,clip,WIN),clip)
    speaks=float((mv>0).mean())              # label-free: how often the statistic has an opinion
    base=auc(lab,V)
    frozen=auc(lab,(0.75*V+0.5*B+0.25*C)/1.5)
    ws=0.5*speaks; wr=0.25*speaks
    rule=auc(lab,(0.75*V+ws*B+wr*C)/(0.75+ws+wr))
    bw,bo=max(((w,auc(lab,(0.75*V+w*B+0.5*w*C)/(0.75+1.5*w))) for w in np.arange(0.0,0.85,0.05)),
              key=lambda t:t[1])
    print(f"{name:<14}{100*speaks:>8.1f}%{0.5:>10.2f}{ws:>8.2f}{bw:>10.2f}"
          f"{base:>11.4f}{frozen:>9.4f}{rule:>9.4f}{bo:>9.4f}")
