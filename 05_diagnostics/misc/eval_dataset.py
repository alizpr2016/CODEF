#!/usr/bin/env python3
"""Apply the Ped2-selected detector to a new dataset WITHOUT re-tuning anything.

Fixed configuration (chosen by clip-disjoint selection on Ped2, never on this set):
    encode  low-delay P, keyint 32, QP 27
    VLM     whole frame at 2x, generic prompt, P(YES) from token logprobs
    codec   mv = 95th percentile of block speed, resi = summed residual energy
    fuse    weights 0.75 / 0.5 / 0.25 over per-frame ranks, clip-local window 15
Any deviation from this is a new experiment and must be labelled as such.
"""
import argparse, csv, json, os
from collections import defaultdict
import numpy as np

G = 8
WIN, W_VLM, W_MV, W_RE = 15, 0.75, 0.5, 0.25


def auc(lab, sc):
    lab = np.asarray(lab, int); sc = np.asarray(sc, float)
    npos, nneg = int((lab == 1).sum()), int((lab == 0).sum())
    if npos == 0 or nneg == 0: return float("nan")
    o = np.argsort(sc, kind="mergesort"); r = np.empty(len(sc)); ss = sc[o]; i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]: j += 1
        r[o[i:j + 1]] = 0.5 * (i + j) + 1.0; i = j + 1
    return (r[lab == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


def rank01(x):
    x = np.asarray(x, float); o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x)); r[o] = np.arange(len(x)); return r / max(len(x) - 1, 1)


def rank_per_clip(x, clip):
    out = np.zeros(len(x))
    for c in np.unique(clip):
        m = clip == c; out[m] = rank01(np.asarray(x)[m])
    return out


def smooth(x, clip, w):
    if w <= 1: return np.asarray(x, float)
    x = np.asarray(x, float); out = x.copy()
    for c in np.unique(clip):
        idx = np.where(clip == c)[0]; v = x[idx]; p = w // 2
        out[idx] = np.convolve(np.pad(v, (p, p), mode="edge"),
                               np.ones(w) / w, mode="valid")[:len(v)]
    return out


def codec_features(work, segs):
    """95th-percentile block speed and summed residual energy, per frame."""
    mv_p95, resi_sum = {}, {}
    for s in segs:
        ci = s["clip_index"]
        p = os.path.join(work, "clip%03d" % ci, "cu_decode_info.csv")
        per = defaultdict(list); maxx = maxy = 0
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                per[int(r["POC"])].append(r)
                maxx = max(maxx, int(r["PosX"]) + int(r["CUSize"]))
                maxy = max(maxy, int(r["PosY"]) + int(r["CUSize"]))
        gw, gh = (maxx + G - 1) // G, (maxy + G - 1) // G
        for poc, rows in per.items():
            mv = np.zeros((gh, gw), np.float32); re_ = np.zeros((gh, gw), np.float32)
            for r in rows:
                x, y, w = int(r["PosX"]), int(r["PosY"]), int(r["CUSize"])
                mag = ((int(r["MVL0x"]) ** 2 + int(r["MVL0y"]) ** 2) ** .5) / 4.0
                e = float(r["SumAbsCoeffY"]) / float(w * w)
                sl = (slice(y // G, min((y + w - 1) // G + 1, gh)),
                      slice(x // G, min((x + w - 1) // G + 1, gw)))
                mv[sl] = np.maximum(mv[sl], mag)
                re_[sl] = np.maximum(re_[sl], e)
            mv_p95[(ci, poc)] = float(np.percentile(mv, 95))
            resi_sum[(ci, poc)] = float(re_.sum())
    return mv_p95, resi_sum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--segments", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--vlm", required=True, help="json from run_cue_conditions.py")
    ap.add_argument("--name", default="dataset")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()

    segs = sorted(json.load(open(a.segments)), key=lambda s: s["source_start_global_gt"])
    gt = [int(float(r["label"])) for r in csv.DictReader(open(a.gt))]
    mvp, res = codec_features(a.work, segs)

    vj = json.load(open(a.vlm))["image"]
    vmap = dict(zip(vj["keys"], vj["scores"]))

    keys, lab, clip = [], [], []
    for s in segs:
        for i in range(s["count"]):
            k = f"{s['clip_index']}:{i}"
            if k not in vmap or (s["clip_index"], i) not in mvp:
                continue
            keys.append(k); lab.append(gt[s["source_start_global_gt"] + i])
            clip.append(s["clip_index"])
    lab = np.array(lab); clip = np.array(clip)
    vlm = np.array([vmap[k] for k in keys])
    mv = np.array([mvp[(int(k.split(":")[0]), int(k.split(":")[1]))] for k in keys])
    re_ = np.array([res[(int(k.split(":")[0]), int(k.split(":")[1]))] for k in keys])

    print(f"\n=== {a.name} ===")
    print(f"frames={len(lab)}  anomalous={int(lab.sum())} ({100*lab.mean():.1f}%)  "
          f"clips={len(set(clip.tolist()))}")
    print(f"  VLM alone            AUC = {auc(lab, vlm):.4f}")
    print(f"  codec speed alone    AUC = {auc(lab, mv):.4f}")
    print(f"  codec residual alone AUC = {auc(lab, re_):.4f}  "
          f"(per-clip ranked: {auc(lab, rank_per_clip(re_, clip)):.4f})")

    def fused(pc):
        A = rank01(smooth(vlm, clip, WIN)); B = rank01(smooth(mv, clip, WIN))
        r = smooth(re_, clip, WIN)
        C = rank_per_clip(r, clip) if pc else rank01(r)
        return (W_VLM * A + W_MV * B + W_RE * C) / (W_VLM + W_MV + W_RE)

    rng = np.random.default_rng(0); cl = np.unique(clip)
    for tag, pc in (("inductive", False), ("transductive resi", True)):
        f = fused(pc); pt = auc(lab, f)
        bs = []
        for _ in range(a.boot):
            pick = rng.choice(cl, size=len(cl), replace=True)
            idx = np.concatenate([np.where(clip == c)[0] for c in pick])
            v = auc(lab[idx], f[idx])
            if np.isfinite(v): bs.append(v)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"  FUSED [{tag:<17}] AUC = {pt:.4f}   95% CI [{lo:.4f}, {hi:.4f}]")

    print("\n  per-clip AUC (fused, transductive):")
    f = fused(True)
    for c in sorted(set(clip.tolist())):
        m = clip == c
        nm = next(s["clip"] for s in segs if s["clip_index"] == c)
        v = auc(lab[m], f[m])
        print(f"    {nm:<10} n={m.sum():<5} anom={int(lab[m].sum()):<5} "
              f"AUC={'  n/a' if np.isnan(v) else f'{v:.4f}'}")


if __name__ == "__main__":
    main()
