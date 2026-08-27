"""GOP comparison at a fixed QP, measured with the final fused detector rather
than with a codec-only oracle."""
import csv, json, os
from collections import defaultdict
import numpy as np
H = os.path.expanduser("~"); G = 8
WIN, WV, WM, WR = 15, 0.75, 0.5, 0.25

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
segs=sorted(json.load(open(f"{H}/qpsweep/qp27/segments.json")),
            key=lambda s:s["source_start_global_gt"])

def feats(work):
    mvp={}; res={}; phase=defaultdict(list)
    for s in segs:
        ci=s["clip_index"]
        p=os.path.join(work,"clip%03d"%ci,"cu_decode_info.csv")
        per=defaultdict(list); mx=my=0
        for r in csv.DictReader(open(p)):
            per[int(r["POC"])].append(r)
            mx=max(mx,int(r["PosX"])+int(r["CUSize"])); my=max(my,int(r["PosY"])+int(r["CUSize"]))
        gw,gh=(mx+G-1)//G,(my+G-1)//G
        for poc,rows in per.items():
            mv=np.zeros((gh,gw),np.float32); re_=np.zeros((gh,gw),np.float32)
            for r in rows:
                x,y,w=int(r["PosX"]),int(r["PosY"]),int(r["CUSize"])
                mag=((int(r["MVL0x"])**2+int(r["MVL0y"])**2)**.5)/4.0
                sl=(slice(y//G,min((y+w-1)//G+1,gh)),slice(x//G,min((x+w-1)//G+1,gw)))
                mv[sl]=np.maximum(mv[sl],mag)
                re_[sl]=np.maximum(re_[sl],float(r["SumAbsCoeffY"])/float(w*w))
            mvp[(ci,poc)]=float(np.percentile(mv,95)); res[(ci,poc)]=float(re_.sum())
            a=mv[mv>0]
            phase[poc%8].append(float(a.mean()) if a.size else 0.0)
    ph=[np.mean(v) for k,v in sorted(phase.items()) if v]
    nz=[x for x in ph if x > 1e-3]
    ratio=(max(nz)/min(nz)) if len(nz) > 1 else float("nan")
    return mvp,res,ratio

CFG=[("hierarchical B, keyint 8", f"{H}/gop27/hierB_k8/work", 3259874),
     ("low-delay P, keyint 8",    f"{H}/gop27/lowdelay_k8/work", 3668549),
     ("low-delay P, keyint 32",   f"{H}/qpsweep/qp27/work", 1019834)]
print(f"{'configuration':<26}{'GOPratio':>9}{'s95':>8}{'fused_i':>9}{'fused_t':>9}{'MB':>7}")
for name,work,size in CFG:
    mvp,res,ratio=feats(work)
    mv=np.array([mvp[(int(k.split(":")[0]),int(k.split(":")[1]))] for k in keys])
    re_=np.array([res[(int(k.split(":")[0]),int(k.split(":")[1]))] for k in keys])
    A=rank01(smooth(vlm,clip,WIN)); B=rank01(smooth(mv,clip,WIN)); rs=smooth(re_,clip,WIN)
    fi=(WV*A+WM*B+WR*rank01(rs))/(WV+WM+WR)
    ft=(WV*A+WM*B+WR*rank_pc(rs,clip))/(WV+WM+WR)
    mb = f"{size/1e6:.2f}" if size else "n/a"
    print(f"{name:<26}{ratio:>9.2f}{auc(lab,mv):>8.4f}{auc(lab,fi):>9.4f}{auc(lab,ft):>9.4f}{mb:>7}")
