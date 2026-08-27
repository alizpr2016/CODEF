#!/usr/bin/env python3
"""Rebuild the official one-class ShanghaiTech Campus test split.

The copy on this machine is the Zhong et al. weakly-supervised reorganisation
(238 train / 199 test).  The 107 videos of the original one-class test set are
exactly the videos that contain an anomaly, which here are split across both
folders: 44 sit in SHANGHAI_Test and 63 in SHANGHAI_TRAIN.  Gathering them back
gives a set directly comparable to the training-free literature.
"""
import csv, json, os
import numpy as np

ROOT = "/home/user/vad/data/shanghaitech"
OUT = "/home/user/ds/shtech_official"
os.makedirs(OUT, exist_ok=True)

entries = []
for split in ("SHANGHAI_Test", "SHANGHAI_TRAIN"):
    F = os.path.join(ROOT, split, "frames")
    L = os.path.join(ROOT, split, "label")
    for c in sorted(os.listdir(F)):
        lp = os.path.join(L, c + ".npy")
        if not os.path.exists(lp):
            continue
        a = np.load(lp)
        if a.sum() == 0:
            continue                       # normal video -> not in the one-class test set
        d = os.path.join(F, c)
        imgs = sorted(x for x in os.listdir(d) if x.lower().endswith((".jpg", ".png")))
        if len(imgs) != len(a):
            print(f"  [WARN] {c}: {len(imgs)} frames but {len(a)} labels -> "
                  f"truncating to {min(len(imgs), len(a))}")
        entries.append((c, d, a, min(len(imgs), len(a))))

entries.sort(key=lambda e: e[0])
segs = []
rows = []
g = 0
for i, (c, d, a, n) in enumerate(entries):
    segs.append(dict(clip_index=i, clip=c, count=n, source_start_global_gt=g,
                     source_path=d))
    for j in range(n):
        rows.append({"frame_idx": g + j, "label": int(a[j])})
    g += n

json.dump(segs, open(os.path.join(OUT, "segments.json"), "w"))
with open(os.path.join(OUT, "ground_truth.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["frame_idx", "label"]); w.writeheader(); w.writerows(rows)

# a flat frames root of symlinks, so the existing scoring code can be reused
FR = os.path.join(OUT, "frames")
os.makedirs(FR, exist_ok=True)
for c, d, a, n in entries:
    link = os.path.join(FR, c)
    if not os.path.islink(link) and not os.path.exists(link):
        os.symlink(d, link)

lab = np.array([r["label"] for r in rows])
print(f"videos={len(entries)}  frames={g}  anomalous={int(lab.sum())} "
      f"({100*lab.mean():.1f}%)")
print(f"wrote {OUT}/segments.json, ground_truth.csv, frames/ (symlinks)")
