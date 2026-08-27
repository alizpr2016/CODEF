#!/usr/bin/env python3
"""Ten independent random overlays.

The random control carries the weight of the central argument, so it cannot
rest on one draw. This regenerates the coverage-matched mask with ten seeds so
the control can be reported as a mean and spread rather than a single number.
"""
import argparse, csv, json, os
from collections import defaultdict
import numpy as np
from PIL import Image

G, PCT, ALPHA = 8, 85, 0.45


def grids(csv_path):
    per = defaultdict(list); maxx = maxy = 0
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            per[int(r["POC"])].append(r)
            maxx = max(maxx, int(r["PosX"]) + int(r["CUSize"]))
            maxy = max(maxy, int(r["PosY"]) + int(r["CUSize"]))
    gw, gh = (maxx + G - 1) // G, (maxy + G - 1) // G
    out = {}
    for poc, rows in per.items():
        mv = np.zeros((gh, gw), np.float32)
        for r in rows:
            x, y, w = int(r["PosX"]), int(r["PosY"]), int(r["CUSize"])
            mag = ((int(r["MVL0x"]) ** 2 + int(r["MVL0y"]) ** 2) ** .5) / 4.0
            sl = (slice(y // G, min((y + w - 1) // G + 1, gh)),
                  slice(x // G, min((x + w - 1) // G + 1, gw)))
            mv[sl] = np.maximum(mv[sl], mag)
        out[poc] = mv
    return out


def threshold(field):
    pos = field[field > 0]
    if pos.size == 0:
        return np.zeros_like(field, bool)
    m = field >= np.percentile(pos, PCT)
    nb = np.zeros_like(m)
    nb[:-1, :] |= m[1:, :]; nb[1:, :] |= m[:-1, :]
    nb[:, :-1] |= m[:, 1:]; nb[:, 1:] |= m[:, :-1]
    return m & nb


def paint(rgb, mask):
    full = np.array(Image.fromarray((mask * 255).astype(np.uint8), mode="L")
                    .resize((rgb.shape[1], rgb.shape[0]), Image.NEAREST)) > 127
    out = rgb.astype(np.float32).copy(); m = full.astype(np.float32)
    out[..., 0] = out[..., 0] * (1 - ALPHA * m) + 255 * (ALPHA * m)
    out[..., 1] *= (1 - ALPHA * m)
    out[..., 2] *= (1 - ALPHA * m)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True)
ap.add_argument("--segments", required=True)
ap.add_argument("--frames-root", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seeds", type=int, default=10)
a = ap.parse_args()

segs = sorted(json.load(open(a.segments)), key=lambda s: s["source_start_global_gt"])
for seed in range(a.seeds):
    rng = np.random.default_rng(1000 + seed)
    for s in segs:
        ci, clip = s["clip_index"], s["clip"]
        gg = grids(os.path.join(a.work, "clip%03d" % ci, "cu_decode_info.csv"))
        d = os.path.join(a.frames_root, clip)
        names = sorted(n for n in os.listdir(d)
                       if n.lower().endswith((".tif", ".tiff", ".jpg", ".png", ".bmp")))
        od = os.path.join(a.out, f"seed{seed}", clip)
        os.makedirs(od, exist_ok=True)
        for i in range(s["count"]):
            if os.path.exists(os.path.join(od, "%06d.png" % i)):
                continue
            rgb = np.array(Image.open(os.path.join(d, names[i])).convert("RGB"))
            m = threshold(gg[i])
            flat = np.zeros(m.size, bool)
            k = int(m.sum())
            if k:
                flat[rng.choice(m.size, size=k, replace=False)] = True
            paint(rgb, flat.reshape(m.shape)).save(os.path.join(od, "%06d.png" % i))
    print(f"  seed {seed} written", flush=True)
print("SEEDS_DONE")
