"""Point AUC/AP (no bootstrap except CoDEF vs Qwen1x) for the rows still missing: ShT tau, UB all; Gemma 2x CoDEF on UB."""
import numpy as np
src = open("/home/user/vad/paper19.py").read(); exec(src[:src.index("PART = ")])
for ds in ("ub",):
    z = load(ds); lab, clip, cov, it, eb = z["lab"], z["clip"], float(z["cov"]), z["it"], z["eb"]
    fr = [(0.62 * cov, z["s95"]), (0.5, z["r"])]; reg = [(0.62 * cov, z["mb"]), (0.5, eb)]; both = fr + reg
    sig = (z["r"] + eb) / 2; call = sched_old(clip, it, sig, TAU); frac = call.mean()
    first = np.zeros(len(clip), bool)
    for k in np.unique(clip): first[np.where(clip == k)[0][0]] = True
    cI = it | first; cU = sched_uniform(clip, frac); p = z["p"]
    q1 = q1_of(z, ds, lab, clip); v1 = cm(q1, clip)
    hp = hold_calls(p, clip, call); main, k = fuse_g(hp, both, "switched")
    print("== %s calls %.2f%% (I %.2f%%)" % (NM[ds], 100 * frac, 100 * cI.mean()), flush=True)
    print("  ref1x AUC %.4f AP %.4f" % (auc(lab, v1), AP(lab, v1)), flush=True)
    print("  CoDEF AUC %.4f AP %.4f kappa %.3f vs1x %s" % (auc(lab, main), AP(lab, main), k, cmp(lab, clip, main, v1) if ds == "ub" else ""), flush=True)
    if ds == "ub":
        for mode in ("fixed", "uncertainty"):
            print("  gate %s %.4f" % (mode, auc(lab, fuse_g(hp, both, mode)[0])), flush=True)
        print("  frame-only %.4f  region-only %.4f" % (auc(lab, fuse_g(hp, fr, "switched")[0]), auc(lab, fuse_g(hp, reg, "switched")[0])), flush=True)
        print("  I-only %.4f  uniform %.4f" % (auc(lab, fuse_g(hold_calls(p, clip, cI), both, "switched")[0]),
              auc(lab, fuse_g(hold_calls(p, clip, cU), both, "switched")[0])), flush=True)
        G = np.load("/home/user/vad/cdf/gem_ub.npz"); gm = fuse_g(hold_calls(G["p"], clip, call), both, "switched")[0]
        print("  Gemma CoDEF AUC %.4f AP %.4f" % (auc(lab, gm), AP(lab, gm)), flush=True)
    for tau in (1.0, 0.25):
        c = sched_old(clip, it, sig, tau)
        print("  tau %.2f calls %.2f%% CoDEF %.4f" % (tau, 100 * c.mean(), auc(lab, fuse_g(hold_calls(p, clip, c), both, "switched")[0])), flush=True)
print("FAST DONE", flush=True)
