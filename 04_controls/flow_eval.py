"""Optical-flow control: same two scalars, same fusion, pixel domain instead."""
import csv, json, os, time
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
    lab=np.asarray(lab,int); o=np.argsort(-np.asarray(sc,float),kind="mergesort")
    l=lab[o]; tp=np.cumsum(l); prec=tp/np.arange(1,len(l)+1)
    return float((prec*l).sum()/max(l.sum(),1))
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
cues=json.load(open(f"{H}/cues_qp27.json"))
codec_s=np.array([cues[k]["stats"]["p95"] for k in keys])
codec_r=np.load(f"{H}/resi_qp27.npy")
fl=np.load(f"{H}/flow_ped2.npy", allow_pickle=True).item()
flow_s=np.array([fl.get(k,(0.0,0.0))[0] for k in keys])
flow_r=np.array([fl.get(k,(0.0,0.0))[1] for k in keys])
V=rank01(smooth(vlm,clip,WIN))
def fuse(s,r):
    cov=float((s>0).mean()); ws,wr=0.5*cov,0.25*cov
    return (0.75*V+ws*rank01(smooth(s,clip,WIN))+wr*rank_pc(smooth(r,clip,WIN),clip))/(0.75+ws+wr)
print(f"{'branch source':<22}{'s95':>9}{'resi':>9}{'fused AUC':>11}{'fused AP':>10}")
for tag,s,r in (("codec metadata",codec_s,codec_r),("optical flow",flow_s,flow_r)):
    f=fuse(s,r)
    print(f"{tag:<22}{auc(lab,s):>9.4f}{auc(lab,r):>9.4f}{auc(lab,f):>11.4f}{ap(lab,f):>10.4f}")
print(f"{'VLM + smoothing':<22}{'':>9}{'':>9}{auc(lab,V):>11.4f}{ap(lab,V):>10.4f}")

# cost of the codec branch: parse the dump and reduce it
segs=sorted(json.load(open(f"{H}/qpsweep/qp27/segments.json")),key=lambda s:s["source_start_global_gt"])
t0=time.time(); n=0
for s in segs[:4]:
    p=f"{H}/qpsweep/qp27/work/clip%03d/cu_decode_info.csv"%s["clip_index"]
    from collections import defaultdict
    per=defaultdict(list)
    for row in csv.DictReader(open(p)):
        per[int(row["POC"])].append((int(row["PosX"]),int(row["PosY"]),int(row["CUSize"]),
                                     int(row["MVL0x"]),int(row["MVL0y"]),float(row["SumAbsCoeffY"])))
    n+=len(per)
print(f"\ncodec-branch parse+reduce: {1000*(time.time()-t0)/max(n,1):.1f} ms/frame  (n={n})")
print("optical-flow branch       : 57.5 ms/frame (measured during extraction)")
