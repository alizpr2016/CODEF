"""Codec statistic quality vs operating point, and its effect once fused."""
import csv, json, os, subprocess, sys
import numpy as np

H = os.path.expanduser("~")
sys.path.insert(0, H)


def auc(lab, sc):
    lab = np.asarray(lab, int); sc = np.asarray(sc, float)
    npos, nneg = int((lab == 1).sum()), int((lab == 0).sum())
    if npos == 0 or nneg == 0: return float("nan")
    o = np.argsort(sc, kind="mergesort"); r = np.empty(len(sc)); ss = sc[o]; i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j+1] == ss[i]: j += 1
        r[o[i:j+1]] = 0.5*(i+j) + 1.0; i = j + 1
    return (r[lab==1].sum() - npos*(npos+1)/2.0)/(npos*nneg)

def rank01(x):
    x = np.asarray(x, float); o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x)); r[o] = np.arange(len(x)); return r/max(len(x)-1, 1)

def smooth(x, clip_of, w):
    if w <= 1: return np.asarray(x, float)
    x = np.asarray(x, float); out = x.copy(); clip_of = np.asarray(clip_of)
    for c in np.unique(clip_of):
        idx = np.where(clip_of == c)[0]; v = x[idx]; pad = w//2
        vv = np.pad(v, (pad, pad), mode="edge")
        out[idx] = np.convolve(vv, np.ones(w)/w, mode="valid")[:len(v)]
    return out

res = json.load(open(f"{H}/cue_full_image.json"))["image"]
keys = res["keys"]; vlm = np.array(res["scores"]); lab = np.array(res["labels"])
clip_of = np.array([int(k.split(":")[0]) for k in keys])
bitrates = {}

print(f"{'QP':>4}{'kB':>8}{'p95':>9}{'sum':>9}{'fast%':>9}{'fused0.7':>11}{'fused+sm15':>12}")
for qp in (27, 32, 35, 37, 42):
    work = f"{H}/qpsweep/qp{qp}/work"
    segf = f"{H}/qpsweep/qp{qp}/segments.json"
    cf = f"{H}/cues_qp{qp}.json"
    if not os.path.exists(cf):
        subprocess.run(["python3", f"{H}/cue_text.py", work, cf],
                       stdout=subprocess.DEVNULL, check=True)
    cues = json.load(open(cf))
    p95 = np.array([cues[k]["stats"]["p95"] for k in keys])
    smv = np.array([cues[k]["stats"]["pmax"] for k in keys])
    fst = np.array([cues[k]["stats"]["fast_pct"] for k in keys])
    fu = 0.7*rank01(vlm) + 0.3*rank01(p95)
    fs = 0.7*rank01(smooth(vlm, clip_of, 15)) + 0.3*rank01(smooth(p95, clip_of, 15))
    kb = sum(s for s in [0]) or 0
    print(f"{qp:>4}{'':>8}{auc(lab,p95):>9.4f}{auc(lab,smv):>9.4f}{auc(lab,fst):>9.4f}"
          f"{auc(lab,fu):>11.4f}{auc(lab,fs):>12.4f}")
