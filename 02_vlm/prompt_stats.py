"""Paired clip-bootstrap and DeLong for the prompt x input matrix.

The differences the argument rests on are a few thousandths of AUC, so they need
a paired test on the same frames rather than two separate confidence intervals."""
import json, os, itertools
import numpy as np
from math import erf, sqrt
H=os.path.expanduser("~")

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

def midrank(x):
    o=np.argsort(x,kind="mergesort"); s=x[o]; n=len(x); r=np.empty(n); i=0
    while i<n:
        j=i
        while j+1<n and s[j+1]==s[i]: j+=1
        r[o[i:j+1]]=0.5*(i+j)+1.0; i=j+1
    return r

def delong(lab, a, b):
    """DeLong test for two correlated ROC curves; returns (AUC_a, AUC_b, z, p)."""
    lab=np.asarray(lab,int); X=[np.asarray(a,float),np.asarray(b,float)]
    pos=lab==1; neg=~pos; m=pos.sum(); n=neg.sum()
    V01=np.zeros((2,m)); V10=np.zeros((2,n)); A=np.zeros(2)
    for k,x in enumerate(X):
        xp, xn = x[pos], x[neg]
        tzp=midrank(np.concatenate([xp,xn]))
        rp=midrank(xp); rn=midrank(xn)
        A[k]=(tzp[:m].sum()-m*(m+1)/2.0)/(m*n)
        V01[k]=(tzp[:m]-rp)/n
        V10[k]=1.0-(tzp[m:]-rn)/m
    S01=np.cov(V01); S10=np.cov(V10)
    S=S01/m+S10/n
    d=A[0]-A[1]
    var=S[0,0]+S[1,1]-2*S[0,1]
    z=d/sqrt(var) if var>0 else 0.0
    p=2*(1-0.5*(1+erf(abs(z)/sqrt(2))))
    return A[0],A[1],z,p

ref=json.load(open(f"{H}/clean_s2.0.json"))["image"]
keys=ref["keys"]; lab=np.array(ref["labels"])
clip=np.array([int(k.split(":")[0]) for k in keys])
S={}
for pr in ("ped2","generic","minimal"):
    for c in ("plain","random","codec_mv"):
        p=f"{H}/ps_{pr}_{c}.json"
        if os.path.exists(p):
            d=json.load(open(p))["image"]
            m=dict(zip(d["keys"],d["scores"]))
            S[(pr,c)]=np.array([m.get(k,0.5) for k in keys])

print(f"{'prompt':<9}{'plain':>9}{'random':>9}{'MV ovl':>9}   {'MV-plain':>10}{'DeLong p':>11}")
rng=np.random.default_rng(0); cl=np.unique(clip)
for pr in ("ped2","generic","minimal"):
    a=S[(pr,"plain")]; r=S[(pr,"random")]; m=S[(pr,"codec_mv")]
    _,_,z,p=delong(lab,m,a)
    print(f"{pr:<9}{auc(lab,a):>9.4f}{auc(lab,r):>9.4f}{auc(lab,m):>9.4f}"
          f"   {auc(lab,m)-auc(lab,a):>+10.4f}{p:>11.2e}")

print("\npaired clip-bootstrap 95% CI on the MV-overlay minus plain difference:")
for pr in ("ped2","generic","minimal"):
    a=S[(pr,"plain")]; m=S[(pr,"codec_mv")]
    ds=[]
    for _ in range(2000):
        pick=rng.choice(cl,size=len(cl),replace=True)
        idx=np.concatenate([np.where(clip==c)[0] for c in pick])
        va,vm=auc(lab[idx],a[idx]),auc(lab[idx],m[idx])
        if np.isfinite(va) and np.isfinite(vm): ds.append(vm-va)
    lo,hi=np.percentile(ds,[2.5,97.5])
    sign="excludes 0" if (lo>0 or hi<0) else "includes 0"
    print(f"  {pr:<9} delta = {np.mean(ds):+.4f}   CI [{lo:+.4f}, {hi:+.4f}]   {sign}")
