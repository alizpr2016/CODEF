#!/usr/bin/env python3
"""Turn HEVC block metadata into an object-level STRUCTURED TEXT cue.

Rationale: a translucent colour overlay asks the VLM to notice a low-contrast
tint.  The same information expressed as text -- how many things move, where,
how fast, how big -- is something a language model can actually reason over, and
it is also the form the cue must take if the RGB frame is dropped entirely.

Requires config-C style encoding (low-delay P), where |MV| is displacement per
frame and therefore comparable across frames.
"""
import csv, json, os, sys
from collections import defaultdict
import numpy as np

G = 8                 # grid cell size in luma samples
MIN_SPEED = 1.0       # px/frame; below this a block is treated as static
MIN_CELLS = 3         # drop specks smaller than this many grid cells


def frame_grids(rows, gw, gh):
    mv = np.zeros((gh, gw), np.float32)
    vx = np.zeros((gh, gw), np.float32)
    vy = np.zeros((gh, gw), np.float32)
    depth = np.zeros((gh, gw), np.float32)
    resi = np.zeros((gh, gw), np.float32)
    for r in rows:
        x, y, w = int(r["PosX"]), int(r["PosY"]), int(r["CUSize"])
        mx, my = int(r["MVL0x"]) / 4.0, int(r["MVL0y"]) / 4.0
        m = (mx * mx + my * my) ** 0.5
        sl = (slice(y // G, min((y + w - 1) // G + 1, gh)),
              slice(x // G, min((x + w - 1) // G + 1, gw)))
        upd = mv[sl] < m
        mv[sl] = np.maximum(mv[sl], m)
        vx[sl] = np.where(upd, mx, vx[sl])
        vy[sl] = np.where(upd, my, vy[sl])
        depth[sl] = float(r["Depth"])
        resi[sl] = np.maximum(resi[sl], float(r["SumAbsCoeffY"]) / float(w * w))
    return mv, vx, vy, depth, resi


def components(mask):
    """4-connected labelling; the grid is tiny so a plain BFS is plenty."""
    h, w = mask.shape
    lab = -np.ones((h, w), int)
    out = []
    for sy in range(h):
        for sx in range(w):
            if not mask[sy, sx] or lab[sy, sx] >= 0:
                continue
            k = len(out); stack = [(sy, sx)]; lab[sy, sx] = k; cells = []
            while stack:
                y, x = stack.pop(); cells.append((y, x))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and lab[ny, nx] < 0:
                        lab[ny, nx] = k; stack.append((ny, nx))
            out.append(cells)
    return out


def describe(mv, vx, vy, depth, W, H):
    mask = mv >= MIN_SPEED
    # one-pass neighbour test: an active cell needs an active neighbour
    nb = np.zeros_like(mask)
    nb[:-1, :] |= mask[1:, :]; nb[1:, :] |= mask[:-1, :]
    nb[:, :-1] |= mask[:, 1:]; nb[:, 1:] |= mask[:, :-1]
    mask &= nb

    objs = []
    for cells in components(mask):
        if len(cells) < MIN_CELLS:
            continue
        ys = np.array([c[0] for c in cells]); xs = np.array([c[1] for c in cells])
        sp = np.array([mv[y, x] for y, x in cells])
        ux = float(np.mean([vx[y, x] for y, x in cells]))
        uy = float(np.mean([vy[y, x] for y, x in cells]))
        objs.append(dict(
            x=int(xs.min() * G), y=int(ys.min() * G),
            w=int((xs.max() - xs.min() + 1) * G), h=int((ys.max() - ys.min() + 1) * G),
            area_pct=round(100.0 * len(cells) / mask.size, 2),
            speed=round(float(sp.mean()), 2),
            peak_speed=round(float(sp.max()), 2),
            dir_deg=int(round(np.degrees(np.arctan2(uy, ux)) % 360)),
            cu_depth=round(float(np.mean([depth[y, x] for y, x in cells])), 1),
            cells=len(cells),
        ))
    objs.sort(key=lambda o: -o["speed"])
    return objs, mask


def frame_stats(mv):
    """Frame-level distribution of block speed.  The object list alone loses
    signal (thresholding discards the tail), so raw percentiles go in as well."""
    act = mv[mv > 0]
    if act.size == 0:
        return dict(p50=0.0, p95=0.0, pmax=0.0, active_pct=0.0, fast_pct=0.0)
    return dict(
        p50=round(float(np.percentile(act, 50)), 2),
        p95=round(float(np.percentile(mv, 95)), 2),
        pmax=round(float(mv.max()), 2),
        active_pct=round(100.0 * float((mv > 0).mean()), 1),
        fast_pct=round(100.0 * float((mv >= 2.0).mean()), 2))


def render(objs, mask, W, H, st=None):
    """Compact, dataset-agnostic text. No class names, no scene priors."""
    lines = [f"HEVC motion report for a {W}x{H} frame at 30 fps.",
             "Values come from block motion vectors in the bitstream; "
             "speed is in pixels per frame.",
             f"moving_regions: {len(objs)}"]
    for i, o in enumerate(objs[:8], 1):
        lines.append(
            f"  region_{i}: box=({o['x']},{o['y']},{o['w']}x{o['h']}) "
            f"area={o['area_pct']}% mean_speed={o['speed']} peak_speed={o['peak_speed']} "
            f"direction={o['dir_deg']}deg block_detail={o['cu_depth']}")
    if objs:
        lines.append(f"fastest_region_speed: {max(o['peak_speed'] for o in objs)}")
        lines.append(f"total_moving_area: {round(sum(o['area_pct'] for o in objs), 2)}%")
    else:
        lines.append("fastest_region_speed: 0")
        lines.append("total_moving_area: 0%")
    if st:
        lines.append(f"frame_speed_median: {st['p50']}  frame_speed_p95: {st['p95']}  "
                     f"frame_speed_max: {st['pmax']}")
        lines.append(f"blocks_with_motion: {st['active_pct']}%  "
                     f"blocks_faster_than_2px: {st['fast_pct']}%")
    return "\n".join(lines)


def main():
    work, out_path = sys.argv[1], sys.argv[2]
    clips = sorted(d for d in os.listdir(work) if d.startswith("clip"))
    allout = {}
    for ci, cd in enumerate(clips):
        p = os.path.join(work, cd, "cu_decode_info.csv")
        per = defaultdict(list); maxx = maxy = 0
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                per[int(r["POC"])].append(r)
                maxx = max(maxx, int(r["PosX"]) + int(r["CUSize"]))
                maxy = max(maxy, int(r["PosY"]) + int(r["CUSize"]))
        gw, gh = (maxx + G - 1) // G, (maxy + G - 1) // G
        for poc in sorted(per):
            mv, vx, vy, depth, resi = frame_grids(per[poc], gw, gh)
            objs, mask = describe(mv, vx, vy, depth, maxx, maxy)
            st = frame_stats(mv)
            allout[f"{ci}:{poc}"] = dict(
                text=render(objs, mask, maxx, maxy, st), objects=objs, stats=st,
                n_obj=len(objs),
                max_speed=max([o["peak_speed"] for o in objs], default=0.0),
                total_area=sum(o["area_pct"] for o in objs))
        print(f"  {cd}: {len(per)} frames, "
              f"mean objects/frame = "
              f"{np.mean([allout[f'{ci}:{p_}']['n_obj'] for p_ in per]):.2f}")
    json.dump(allout, open(out_path, "w"))
    print(f"wrote {len(allout)} frame cues -> {out_path}")


if __name__ == "__main__":
    main()
