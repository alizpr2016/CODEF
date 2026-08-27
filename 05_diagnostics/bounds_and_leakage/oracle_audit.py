#!/usr/bin/env python3
"""Cue-only oracle audit: measure how much VAD signal the codec metadata carries
BEFORE any VLM is involved.  Also checks GT alignment and GOP-induced MV bias."""
import csv, json, os, sys, glob
from collections import Counter, defaultdict
import numpy as np

WORK = sys.argv[1]                     # .../work  (clip000, clip001, ...)
SEGS = sys.argv[2]                     # clip_segments.json
GTCSV = sys.argv[3]                    # ground_truth.csv for that root
G = int(sys.argv[4]) if len(sys.argv) > 4 else 8


def auc(lab, sc):
    lab = np.asarray(lab, int); sc = np.asarray(sc, float)
    ok = np.isfinite(sc); lab, sc = lab[ok], sc[ok]
    npos, nneg = int((lab == 1).sum()), int((lab == 0).sum())
    if npos == 0 or nneg == 0: return float("nan")
    order = np.argsort(sc, kind="mergesort"); ranks = np.empty(len(sc)); ss = sc[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j+1] == ss[i]: j += 1
        ranks[order[i:j+1]] = 0.5*(i+j) + 1.0
        i = j + 1
    return (ranks[lab == 1].sum() - npos*(npos+1)/2.0) / (npos*nneg)


segs = json.load(open(SEGS))
gt_all = [int(float(r["label"])) for r in csv.DictReader(open(GTCSV))]
print(f"GT source: {GTCSV}  frames={len(gt_all)}  anomalous={sum(gt_all)}")

# ---- per clip: parse CU csv into per-POC grids -------------------------------
feat = {}          # (clip_index, poc) -> dict of scalars
gop_mag = defaultdict(list)
refl1_used = 0
rows_total = 0
predmode = Counter()

for seg in segs:
    ci = seg["clip_index"]
    cdir = os.path.join(WORK, f"clip{ci:03d}")
    csvp = os.path.join(cdir, "cu_decode_info.csv")
    if not os.path.exists(csvp):
        print(f"  [miss] {csvp}"); continue

    per_poc = defaultdict(list)
    maxx = maxy = 0
    with open(csvp, newline="") as f:
        for r in csv.DictReader(f):
            rows_total += 1
            predmode[r["PredMode"].strip()] += 1
            if int(r["RefIdxL1"]) >= 0: refl1_used += 1
            per_poc[int(r["POC"])].append(r)
            maxx = max(maxx, int(r["PosX"]) + int(r["CUSize"]))
            maxy = max(maxy, int(r["PosY"]) + int(r["CUSize"]))

    gw, gh = (maxx + G - 1)//G, (maxy + G - 1)//G
    for poc, rows in per_poc.items():
        mv = np.zeros((gh, gw), np.float32)
        resi = np.zeros((gh, gw), np.float32)
        intra = np.zeros((gh, gw), np.float32)
        for r in rows:
            x, y, w = int(r["PosX"]), int(r["PosY"]), int(r["CUSize"])
            l0 = (int(r["MVL0x"])**2 + int(r["MVL0y"])**2) ** .5
            l1 = (int(r["MVL1x"])**2 + int(r["MVL1y"])**2) ** .5
            m = max(l0, l1) / 4.0
            re_ = float(r["SumAbsCoeffY"]) / float(w*w)
            isi = 1.0 if r["PredMode"].strip() == "INTRA" else 0.0
            gx0, gy0 = x//G, y//G
            gx1, gy1 = (x+w-1)//G, (y+w-1)//G
            sl = (slice(gy0, min(gy1+1, gh)), slice(gx0, min(gx1+1, gw)))
            mv[sl] = np.maximum(mv[sl], m)
            resi[sl] = np.maximum(resi[sl], re_)
            intra[sl] = isi
        act = mv > 0
        feat[(ci, poc)] = dict(
            area=float(act.mean()),
            mean_mv=float(mv[act].mean()) if act.any() else 0.0,
            max_mv=float(mv.max()),
            sum_mv=float(mv.sum()),
            p95_mv=float(np.percentile(mv, 95)),
            resi=float(resi.sum()),
            intra=float(intra.mean()),
        )
        gop_mag[poc % 8].append(feat[(ci, poc)]["mean_mv"])

print(f"\nrows={rows_total}  PredMode={dict(predmode)}")
print(f"blocks using RefIdxL1 >= 0 (B-frames): {refl1_used} "
      f"({100.0*refl1_used/max(rows_total,1):.1f}%)")

# ---- GOP phase bias ---------------------------------------------------------
print("\n--- mean|MV| by GOP phase (poc mod 8) ---  flat => distance-normalised")
ph = []
for k in range(8):
    v = gop_mag.get(k, [])
    if v:
        ph.append(np.mean(v))
        print(f"  phase {k}: n={len(v):<4} mean|MV|={np.mean(v):7.3f}")
if len(ph) > 1 and min(ph) > 0:
    print(f"  max/min = {max(ph)/min(ph):.2f}  "
          f"-> {'OK' if max(ph)/min(ph) < 1.5 else 'BIASED BY REFERENCE DISTANCE'}")

# ---- build aligned sequences ------------------------------------------------
keys = ["area", "mean_mv", "max_mv", "sum_mv", "p95_mv", "resi", "intra"]
seq = {k: [] for k in keys}
lab = []
missing = 0
for seg in sorted(segs, key=lambda s: s["start"]):
    ci = seg["clip_index"]; n = seg["count"]; g0 = seg["source_start_global_gt"]
    for i in range(n):
        f = feat.get((ci, i))
        if f is None: missing += 1; continue
        for k in keys: seq[k].append(f[k])
        lab.append(gt_all[g0 + i])
print(f"\naligned frames={len(lab)}  anomalous={sum(lab)}  missing_poc={missing}")

print("\n=== CUE-ONLY ORACLE AUC (no VLM) ===")
res = {}
for k in keys:
    a = auc(lab, seq[k])
    res[k] = a
    print(f"  {k:<10} AUC = {a:.4f}")

best = max(res, key=lambda k: abs(res[k]-0.5) if np.isfinite(res[k]) else -1)
print(f"\n--- shift sweep on '{best}' (best should be 0) ---")
s0 = np.array(seq[best]); L = np.array(lab)
bb = (None, -1)
for s in range(-8, 9):
    if s >= 0: a_, b_ = L[s:], s0[:len(L)-s]
    else:      a_, b_ = L[:s], s0[-s:len(L)]
    n = min(len(a_), len(b_))
    if n < 100: continue
    v = auc(a_[:n], b_[:n])
    if abs(v-0.5) > abs(bb[1]-0.5) if bb[0] is not None else True: bb = (s, v)
    print(f"  shift {s:+3d}: AUC={v:.4f}")
print(f"  best shift = {bb[0]:+d} (AUC {bb[1]:.4f})")
