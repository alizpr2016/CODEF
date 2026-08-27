#!/usr/bin/env python3
"""Reduce one CU dump to the two per-frame codec statistics the detector needs,
so the multi-megabyte dump can be deleted right away."""
import csv, sys
from collections import defaultdict
import numpy as np

G = 8
src, dst = sys.argv[1], sys.argv[2]

per = defaultdict(list)
maxx = maxy = 0
with open(src, newline="") as f:
    for r in csv.DictReader(f):
        per[int(r["POC"])].append((int(r["PosX"]), int(r["PosY"]), int(r["CUSize"]),
                                   int(r["MVL0x"]), int(r["MVL0y"]),
                                   float(r["SumAbsCoeffY"])))
        maxx = max(maxx, int(r["PosX"]) + int(r["CUSize"]))
        maxy = max(maxy, int(r["PosY"]) + int(r["CUSize"]))

gw, gh = (maxx + G - 1) // G, (maxy + G - 1) // G
pocs = sorted(per)
mv_p95 = np.zeros(len(pocs), np.float32)
resi_sum = np.zeros(len(pocs), np.float32)
for i, poc in enumerate(pocs):
    mv = np.zeros((gh, gw), np.float32)
    re_ = np.zeros((gh, gw), np.float32)
    for x, y, w, mx, my, coeff in per[poc]:
        mag = ((mx * mx + my * my) ** 0.5) / 4.0
        sl = (slice(y // G, min((y + w - 1) // G + 1, gh)),
              slice(x // G, min((x + w - 1) // G + 1, gw)))
        mv[sl] = np.maximum(mv[sl], mag)
        re_[sl] = np.maximum(re_[sl], coeff / float(w * w))
    mv_p95[i] = np.percentile(mv, 95)
    resi_sum[i] = re_.sum()

np.savez_compressed(dst, poc=np.array(pocs), mv_p95=mv_p95, resi_sum=resi_sum)
print(f"    {dst}: {len(pocs)} frames")
