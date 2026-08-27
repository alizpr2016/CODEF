#!/usr/bin/env python3
"""Normalise motion vectors by reference distance instead of re-encoding.

Changing the encoder is not available to a surveillance system that receives a
stream it does not control, and it sits badly with the premise that the metadata
comes free with a decode. The reference picture order count is available at
parse time -- the decoder prints its reference lists per picture -- so |v| can be
divided by the true temporal distance without touching the encoder.

This measures whether that recovers what the low-delay GOP recovers.
"""
import argparse, csv, json, os, re
from collections import defaultdict
import numpy as np

G = 8


def parse_ref_lists(hm_log):
    """POC -> (L0 list, L1 list) from the decoder's own slice-header dump."""
    out = {}
    pat = re.compile(r"POC\s+(\d+).*?\[L0([^\]]*)\]\s*\[L1([^\]]*)\]")
    with open(hm_log, errors="ignore") as f:
        for line in f:
            m = pat.search(line)
            if not m:
                continue
            out[int(m.group(1))] = ([int(x) for x in m.group(2).split()],
                                    [int(x) for x in m.group(3).split()])
    return out


def frame_p95(csv_path, refs, normalise):
    per = defaultdict(list); maxx = maxy = 0
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            per[int(r["POC"])].append(r)
            maxx = max(maxx, int(r["PosX"]) + int(r["CUSize"]))
            maxy = max(maxy, int(r["PosY"]) + int(r["CUSize"]))
    gw, gh = (maxx + G - 1) // G, (maxy + G - 1) // G
    out = {}; dists = []
    for poc, rows in per.items():
        mv = np.zeros((gh, gw), np.float32)
        l0, l1 = refs.get(poc, ([], []))
        for r in rows:
            comps = []
            for tag, lst in (("L0", l0), ("L1", l1)):
                idx = int(r["RefIdx" + tag])
                if idx < 0:
                    continue
                mag = ((int(r["MV" + tag + "x"]) ** 2 +
                        int(r["MV" + tag + "y"]) ** 2) ** .5) / 4.0
                if normalise:
                    d = max(abs(poc - lst[idx]) if idx < len(lst) else 1, 1)
                    dists.append(d)
                    mag /= d
                comps.append(mag)
            if not comps:
                continue
            m = float(np.mean(comps)) if normalise else float(max(comps))
            x, y, w = int(r["PosX"]), int(r["PosY"]), int(r["CUSize"])
            sl = (slice(y // G, min((y + w - 1) // G + 1, gh)),
                  slice(x // G, min((x + w - 1) // G + 1, gw)))
            mv[sl] = np.maximum(mv[sl], m)
        out[poc] = float(np.percentile(mv, 95))
    return out, dists


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--segments", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--normalise", action="store_true")
    a = ap.parse_args()
    segs = sorted(json.load(open(a.segments)), key=lambda s: s["source_start_global_gt"])
    p95 = {}; alld = []
    for s in segs:
        ci = s["clip_index"]
        d = os.path.join(a.work, "clip%03d" % ci)
        refs = parse_ref_lists(os.path.join(d, "hm.log"))
        vals, dists = frame_p95(os.path.join(d, "cu_decode_info.csv"), refs, a.normalise)
        alld += dists
        for poc, v in vals.items():
            p95["%d:%d" % (ci, poc)] = v
    np.save(a.out, p95, allow_pickle=True)
    if alld:
        u, c = np.unique(alld, return_counts=True)
        print("  reference distances: " + " ".join(
            "%d:%.0f%%" % (k, 100.0 * v / len(alld)) for k, v in zip(u, c)
            if v / len(alld) > 0.01))
    print("  wrote %d frames -> %s" % (len(p95), a.out))


if __name__ == "__main__":
    main()
