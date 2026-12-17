#!/usr/bin/env python3
"""Compressed-domain trigger vs a pixel-domain trigger (mean absolute frame difference, MoG-VLM-like) at the SAME call
budget, both on I-frames + triggered frames, same held VLM, same evidence and gate.  AUC with paired clip bootstrap,
event recall at 5% frame-level false-alarm rate and median detection delay.  usage: pixtrig.py ds..."""
import sys, numpy as np
src = open("/home/user/vad/rev3.py").read(); exec(src[:src.index("for ds in sys.argv[1:]:")])
for ds in sys.argv[1:]:
    z = load(ds); lab, clip, cov, it, eb = z["lab"], z["clip"], float(z["cov"]), z["it"], z["eb"]
    both = [(0.62 * cov, z["s95"]), (0.5, z["r"]), (0.62 * cov, z["mb"]), (0.5, eb)]; p = z["p"].astype(float)
    pix = np.load("/home/user/vad/cdf/pix_%s.npy" % ds).astype(float)
    rk = (np.argsort(np.argsort(pix, kind="mergesort"), kind="mergesort") + 0.5) / len(pix)   # rank-calibrated, like the ECDF
    c0 = sched_old(clip, it, (z["r"] + eb) / 2, TAU); f0 = c0.mean()
    lo, hi = 0.01, 20.0
    for _ in range(40):
        mid = (lo + hi) / 2; f = sched_old(clip, it, rk, mid).mean()
        if f > f0: lo = mid
        else: hi = mid
    cp = sched_old(clip, it, rk, hi); u = sched_uniform(clip, f0)
    s0 = fuse_g(hold_calls(p, clip, c0), both, "switched")[0]; sp = fuse_g(hold_calls(p, clip, cp), both, "switched")[0]
    su = fuse_g(hold_calls(p, clip, u), both, "switched")[0]
    ev = events(lab, clip); a, b, c = evstats(lab, ev, s0), evstats(lab, ev, sp), evstats(lab, ev, su)
    print("== %s calls codec %.2f%% pixel %.2f%% (theta_pix %.3f) | AUC codec %.4f pixel %.4f uniform %.4f | codec-pixel %s | "
          "event recall codec %.3f pixel %.3f uniform %.3f | median delay codec %s pixel %s uniform %s fr (events %d)" % (
          NM.get(ds, ds), 100 * f0, 100 * cp.mean(), hi, auc(lab, s0), auc(lab, sp), auc(lab, su), cmp(lab, clip, s0, sp),
          a[0], b[0], c[0], a[1], b[1], c[1], len(ev)), flush=True)
print("PIXTRIG DONE", flush=True)
