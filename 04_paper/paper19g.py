"""Gemma-4 rows against Gemma-4 at 1x on every frame (reference), CoDEF = row 19 schedule.  Bootstrap 2000."""
import json, os, numpy as np
src = open("/home/user/vad/paper19.py").read(); exec(src[:src.index("PART = ")])
for ds in ("ped2", "av", "sh", "ub"):
    z = load(ds); lab, clip, cov, it, eb = z["lab"], z["clip"], float(z["cov"]), z["it"], z["eb"]
    f = "/home/user/vad/output/vlm_scores/gem1x_%s.json" % ds
    if not os.path.exists(f): print("== %s  no Gemma 1x" % NM[ds], flush=True); continue
    res = json.load(open(f)); g1 = np.full(len(lab), np.nan)
    for k in np.unique(clip):
        i = np.where(clip == k)[0]
        for n in range(len(i)):
            x = res.get("%d:%d" % (k, n))
            if x is not None: g1[i[n]] = x
    if np.isnan(g1).any(): print("== %s  Gemma 1x incomplete (%d missing)" % (NM[ds], int(np.isnan(g1).sum())), flush=True); continue
    G = np.load("/home/user/vad/cdf/gem_%s.npz" % ds); assert (G["lab"] == lab).all(); p2 = G["p"]
    fr = [(0.62 * cov, z["s95"]), (0.5, z["r"])]; reg = [(0.62 * cov, z["mb"]), (0.5, eb)]; both = fr + reg
    call = sched_old(clip, it, (z["r"] + eb) / 2, TAU)
    v1, v2 = cm(g1, clip), cm(p2, clip); hp = hold_calls(p2, clip, call); main, k = fuse_g(hp, both, "switched")
    print("== %s  calls %.2f%%  corr(1x,2x) %.3f" % (NM[ds], 100 * call.mean(), np.corrcoef(g1, p2)[0, 1]), flush=True)
    print("   Gemma 1x every frame (reference)        AUC %.4f  AP %.4f" % (auc(lab, v1), AP(lab, v1)), flush=True)
    for name, s in (("Gemma 2x every frame", v2), ("Gemma 2x held (I + trigger)", hp), ("CoDEF (Gemma 2x)", main)):
        print("   %-40s AUC %.4f  AP %.4f  vs Gemma1x %s" % (name, auc(lab, s), AP(lab, s), cmp(lab, clip, s, v1)), flush=True)
    print("   kappa %.3f" % k, flush=True)
print("PAPER19G DONE", flush=True)
