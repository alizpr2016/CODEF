#!/usr/bin/env python3
"""Pixel-domain motion baseline.

Whether the gain comes from the compressed domain or simply from motion cannot
be told apart without computing the same two scalars from pixels. This runs
Farneback optical flow on the decoded frames, reduces it on the same 8-pixel
grid with the same percentile, and also times both routes so the comparison can
be made on cost rather than only on accuracy.
"""
import argparse, json, os, time
import numpy as np
import cv2

G = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", required=True)
    ap.add_argument("--frames-root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    segs = sorted(json.load(open(a.segments)), key=lambda s: s["source_start_global_gt"])
    s95 = {}
    t_flow = 0.0
    n = 0
    for s in segs:
        ci, clip = s["clip_index"], s["clip"]
        d = os.path.join(a.frames_root, clip)
        names = sorted(x for x in os.listdir(d)
                       if x.lower().endswith((".tif", ".tiff", ".jpg", ".png", ".bmp")))
        prev = None
        for i in range(s["count"]):
            img = cv2.imread(os.path.join(d, names[i]), cv2.IMREAD_GRAYSCALE)
            if prev is None:
                s95[f"{ci}:{i}"] = 0.0
                prev = img
                continue
            t0 = time.time()
            fl = cv2.calcOpticalFlowFarneback(prev, img, None,
                                              0.5, 3, 15, 3, 5, 1.2, 0)
            mag = np.sqrt(fl[..., 0] ** 2 + fl[..., 1] ** 2)
            h, w = mag.shape
            gh, gw = h // G, w // G
            cell = mag[:gh * G, :gw * G].reshape(gh, G, gw, G).max(axis=(1, 3))
            t_flow += time.time() - t0
            n += 1
            s95[f"{ci}:{i}"] = float(np.percentile(cell, 95))
            prev = img
        print(f"  {clip}: {s['count']} frames", flush=True)
    json.dump(s95, open(a.out, "w"))
    print(f"wrote {len(s95)} values -> {a.out}")
    print(f"optical flow cost: {1000*t_flow/max(n,1):.2f} ms/frame over {n} frames")


if __name__ == "__main__":
    main()
