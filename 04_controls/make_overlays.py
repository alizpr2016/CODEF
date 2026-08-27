#!/usr/bin/env python3
"""Render the overlay conditions so they can be re-scored with the
log-probability read-out.

The original seven-condition audit was scored by parsing an integer from the
reply.  That is the read-out this work argues against, so the overlay
conclusion has to be re-established under the read-out actually used.

Conditions written here:
  codec_mv   translucent red over the thresholded block-speed mask
  codec_mvr  same, mask from speed OR residual energy
  random     a coverage-matched random mask (the control that separates cue
             placement from the mere presence of an overlay)
  pixel      translucent red over a pixel-difference mask
"""
import argparse, csv, json, os
from collections import defaultdict
import numpy as np
from PIL import Image

G = 8
PCT = 85
ALPHA = 0.45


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
        mv = np.zeros((gh, gw), np.float32); re_ = np.zeros((gh, gw), np.float32)
        for r in rows:
            x, y, w = int(r["PosX"]), int(r["PosY"]), int(r["CUSize"])
            mag = ((int(r["MVL0x"]) ** 2 + int(r["MVL0y"]) ** 2) ** .5) / 4.0
            sl = (slice(y // G, min((y + w - 1) // G + 1, gh)),
                  slice(x // G, min((x + w - 1) // G + 1, gw)))
            mv[sl] = np.maximum(mv[sl], mag)
            re_[sl] = np.maximum(re_[sl], float(r["SumAbsCoeffY"]) / float(w * w))
        out[poc] = (mv, re_)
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


def random_like(mask, rng):
    """Same number of active cells, placed at random."""
    out = np.zeros(mask.size, bool)
    k = int(mask.sum())
    if k:
        out[rng.choice(mask.size, size=k, replace=False)] = True
    return out.reshape(mask.shape)


def paint(rgb, mask):
    full = np.array(Image.fromarray((mask * 255).astype(np.uint8), mode="L")
                    .resize((rgb.shape[1], rgb.shape[0]), Image.NEAREST)) > 127
    out = rgb.astype(np.float32).copy(); m = full.astype(np.float32)
    out[..., 0] = out[..., 0] * (1 - ALPHA * m) + 255 * (ALPHA * m)
    out[..., 1] *= (1 - ALPHA * m)
    out[..., 2] *= (1 - ALPHA * m)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--segments", required=True)
    ap.add_argument("--frames-root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    segs = sorted(json.load(open(args.segments)), key=lambda s: s["source_start_global_gt"])
    rng = np.random.default_rng(0)
    conds = ["codec_mv", "codec_mvr", "random", "pixel"]
    for c in conds:
        os.makedirs(os.path.join(args.out, c), exist_ok=True)

    for s in segs:
        ci, clip = s["clip_index"], s["clip"]
        gg = grids(os.path.join(args.work, "clip%03d" % ci, "cu_decode_info.csv"))
        d = os.path.join(args.frames_root, clip)
        names = sorted(n for n in os.listdir(d)
                       if n.lower().endswith((".tif", ".tiff", ".jpg", ".png", ".bmp")))
        for c in conds:
            os.makedirs(os.path.join(args.out, c, clip), exist_ok=True)
        prev = None
        for i in range(s["count"]):
            rgb = np.array(Image.open(os.path.join(d, names[i])).convert("RGB"))
            mv, re_ = gg[i]
            m_mv = threshold(mv)
            m_mvr = m_mv | threshold(re_)
            m_rnd = random_like(m_mv, rng)
            if prev is None:
                m_pix = np.zeros_like(m_mv)
            else:
                diff = np.abs(rgb.astype(np.int16) - prev).mean(axis=2)
                small = np.array(Image.fromarray(diff.astype(np.uint8))
                                 .resize((m_mv.shape[1], m_mv.shape[0]), Image.BILINEAR),
                                 dtype=np.float32)
                m_pix = threshold(small)
            prev = rgb.astype(np.int16)
            for c, m in (("codec_mv", m_mv), ("codec_mvr", m_mvr),
                         ("random", m_rnd), ("pixel", m_pix)):
                paint(rgb, m).save(os.path.join(args.out, c, clip, "%06d.png" % i))
        print(f"  {clip}: {s['count']} frames x {len(conds)} conditions", flush=True)
    print("overlays written ->", args.out)


if __name__ == "__main__":
    main()
