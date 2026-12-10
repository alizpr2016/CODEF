#!/usr/bin/env python3
"""Codec grids with reference-distance normalisation done properly.

Under a hierarchical-B GOP a motion vector's magnitude scales with how far its
reference picture is, and the distance is not constant: the decoder log lists,
for every picture, the picture order counts in each reference list.  Resolving
`RefIdx` against that list turns the raw vector into displacement per picture
interval, which is the correction the letter claims.  Bi-predicted units keep
the larger of the two valid-list magnitudes.

The raw, uncorrected magnitude is stored alongside it so the raw-MV control row
costs no extra decode, and each picture's slice type and slice QP are recorded
so the coefficient statistic can be calibrated conditionally on them.

Usage: clip_grids3.py cu_decode_info.csv hm.log out.npz
"""
import csv, re, sys
from collections import defaultdict
import numpy as np

G = 8
src, log, dst = sys.argv[1], sys.argv[2], sys.argv[3]

POCRE = re.compile(
    r"POC\s+(\d+)\s+TId:\s*\d+\s*\(\s*([IPB])-SLICE,\s*QP\s*(\d+)\s*\)"
    r".*?\[L0([^\]]*)\]\s*\[L1([^\]]*)\]")
meta = {}
with open(log, errors="ignore") as f:
    for line in f:
        m = POCRE.search(line)
        if not m:
            continue
        poc = int(m.group(1))
        l0 = [int(x) for x in m.group(4).split()]
        l1 = [int(x) for x in m.group(5).split()]
        meta[poc] = (m.group(2), int(m.group(3)), l0, l1)

per = defaultdict(list)
maxx = maxy = 0
with open(src, newline="") as f:
    for r in csv.DictReader(f):
        per[int(r["POC"])].append((
            int(r["PosX"]), int(r["PosY"]), int(r["CUSize"]),
            int(r["MVL0x"]), int(r["MVL0y"]), int(r["MVL1x"]), int(r["MVL1y"]),
            int(r["RefIdxL0"]), int(r["RefIdxL1"]),
            float(r["SumAbsCoeffY"]), int(r["Depth"]), r["PredMode"].strip()))
        maxx = max(maxx, int(r["PosX"]) + int(r["CUSize"]))
        maxy = max(maxy, int(r["PosY"]) + int(r["CUSize"]))

gw, gh = (maxx + G - 1) // G, (maxy + G - 1) // G
pocs = sorted(per)
n = len(pocs)
MVN = np.zeros((n, gh, gw), np.float16)   # reference-distance normalised
MVR = np.zeros((n, gh, gw), np.float16)   # raw, for the uncorrected control
RE = np.zeros((n, gh, gw), np.float16)
IN = np.zeros((n, gh, gw), np.uint8)
DP = np.zeros((n, gh, gw), np.uint8)
SZ = np.zeros((n, gh, gw), np.uint8)
ST = np.zeros(n, np.uint8)                # 0 = I, 1 = P, 2 = B
SQ = np.zeros(n, np.uint8)
dist_hist = defaultdict(int)

for i, poc in enumerate(pocs):
    st, qp, l0, l1 = meta.get(poc, ("P", 0, [], []))
    ST[i] = {"I": 0, "P": 1, "B": 2}[st]
    SQ[i] = qp
    mvn = np.zeros((gh, gw), np.float32)
    mvr = np.zeros((gh, gw), np.float32)
    re_ = np.zeros((gh, gw), np.float32)
    intra = np.zeros((gh, gw), np.uint8)
    dep = np.zeros((gh, gw), np.uint8)
    sz = np.zeros((gh, gw), np.uint8)
    for (x, y, w, m0x, m0y, m1x, m1y, r0, r1, coeff, d, mode) in per[poc]:
        sl = (slice(y // G, min((y + w - 1) // G + 1, gh)),
              slice(x // G, min((x + w - 1) // G + 1, gw)))
        dep[sl] = d
        sz[sl] = min(w, 255)
        re_[sl] = np.maximum(re_[sl], coeff / float(w * w))
        if mode == "INTRA":
            intra[sl] = 1
            continue
        un = rw = 0.0
        for (mx, my, ri, lst) in ((m0x, m0y, r0, l0), (m1x, m1y, r1, l1)):
            if ri < 0 or ri >= len(lst):
                continue
            mag = (mx * mx + my * my) ** 0.5 / 4.0
            dt = max(abs(poc - lst[ri]), 1)
            dist_hist[dt] += 1
            un = max(un, mag / dt)
            rw = max(rw, mag)
        mvn[sl] = np.maximum(mvn[sl], un)
        mvr[sl] = np.maximum(mvr[sl], rw)
    MVN[i] = mvn; MVR[i] = mvr; RE[i] = re_
    IN[i] = intra; DP[i] = dep; SZ[i] = sz

np.savez_compressed(dst, poc=np.array(pocs), mv=MVN, mv_raw=MVR, re=RE,
                    intra=IN, depth=DP, cusize=SZ, stype=ST, sqp=SQ,
                    disthist=np.array(sorted(dist_hist.items()), dtype=np.int64))
tot = sum(dist_hist.values())
share = {k: round(100.0 * v / max(tot, 1), 1) for k, v in sorted(dist_hist.items())}
print(f"    {dst}: {n} frames, grid {gh}x{gw}, ref-distance share {share}")
