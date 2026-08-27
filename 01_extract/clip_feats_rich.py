#!/usr/bin/env python3
"""Reduce one CU dump to a rich per-frame feature set.

The two statistics used so far (95th-percentile block speed, summed residual)
are weak on ShanghaiTech, where a busy scene sets the percentile and the
anomalous object is only a small part of the motion. This computes a wider set
so a better pair can be selected by clip-disjoint validation rather than
guessed.
"""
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
                                   float(r["SumAbsCoeffY"]), int(r["Depth"]),
                                   r["PredMode"].strip()))
        maxx = max(maxx, int(r["PosX"]) + int(r["CUSize"]))
        maxy = max(maxy, int(r["PosY"]) + int(r["CUSize"]))

gw, gh = (maxx + G - 1) // G, (maxy + G - 1) // G
pocs = sorted(per)
NAMES = ["mv_p50", "mv_p90", "mv_p95", "mv_p99", "mv_max", "mv_mean_act",
         "area_gt1", "area_gt2", "area_gt4", "mv_sum",
         "re_sum", "re_p95", "re_p99", "re_max", "re_mean_act",
         "intra_rate", "depth_mean", "blob_max", "blob_top_speed",
         "mv_p99_over_p50", "re_at_fast"]
F = np.zeros((len(pocs), len(NAMES)), np.float32)


def blobs(mask, mv):
    """Largest connected component by area x mean speed, and its speed."""
    h, w = mask.shape
    seen = np.zeros((h, w), bool)
    best_score = best_speed = 0.0
    for sy in range(h):
        for sx in range(w):
            if not mask[sy, sx] or seen[sy, sx]:
                continue
            stack = [(sy, sx)]; seen[sy, sx] = True; cells = []
            while stack:
                y, x = stack.pop(); cells.append((y, x))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True; stack.append((ny, nx))
            sp = float(np.mean([mv[y, x] for y, x in cells]))
            sc = len(cells) * sp
            if sc > best_score:
                best_score, best_speed = sc, sp
    return best_score, best_speed


for i, poc in enumerate(pocs):
    mv = np.zeros((gh, gw), np.float32)
    re_ = np.zeros((gh, gw), np.float32)
    dep = np.zeros((gh, gw), np.float32)
    intra = np.zeros((gh, gw), np.float32)
    for x, y, w, mx, my, coeff, d, mode in per[poc]:
        mag = ((mx * mx + my * my) ** 0.5) / 4.0
        sl = (slice(y // G, min((y + w - 1) // G + 1, gh)),
              slice(x // G, min((x + w - 1) // G + 1, gw)))
        mv[sl] = np.maximum(mv[sl], mag)
        re_[sl] = np.maximum(re_[sl], coeff / float(w * w))
        dep[sl] = d
        intra[sl] = 1.0 if mode == "INTRA" else 0.0
    act = mv > 0
    fast = mv >= 2.0
    bs, bsp = blobs(fast, mv)
    p50 = float(np.percentile(mv, 50)); p99 = float(np.percentile(mv, 99))
    F[i] = [p50, float(np.percentile(mv, 90)), float(np.percentile(mv, 95)), p99,
            float(mv.max()), float(mv[act].mean()) if act.any() else 0.0,
            float((mv >= 1).mean()), float((mv >= 2).mean()), float((mv >= 4).mean()),
            float(mv.sum()),
            float(re_.sum()), float(np.percentile(re_, 95)), float(np.percentile(re_, 99)),
            float(re_.max()), float(re_[act].mean()) if act.any() else 0.0,
            float(intra.mean()), float(dep.mean()), bs, bsp,
            p99 / max(p50, 1e-6),
            float(re_[fast].mean()) if fast.any() else 0.0]

np.savez_compressed(dst, poc=np.array(pocs), F=F, names=np.array(NAMES))
print(f"    {dst}: {len(pocs)} frames x {len(NAMES)} features")
