"""Diagnosis of the Gemma-4 UBnormal loss: decomposition, gate, score resolution, boundaries, per-clip influence."""
import json, numpy as np
src = open("/home/user/vad/paper19.py").read(); exec(src[:src.index("PART = ")])
def ld1(ds, lab, clip, f):
    res = json.load(open(f)); g = np.full(len(lab), np.nan)
    for k in np.unique(clip):
        i = np.where(clip == k)[0]
        for n in range(len(i)):
            x = res.get("%d:%d" % (k, n))
            if x is not None: g[i[n]] = x
    return g
def gate_stats(q, parts):
    k = kappa(q, parts); r = (2 * k - 1) if k >= 0.62 else 0.0
    gA = 1 - np.abs(2 * q - 1); g = np.maximum(gA, r * (1 - q)); return k, r, g
def sub_auc(lab, s, m):
    return auc(lab[m], s[m]) if 0 < lab[m].mean() < 1 else float("nan")
for ds in ("ub",):
    z = load(ds); lab, clip, cov, it, eb = z["lab"], z["clip"], float(z["cov"]), z["it"], z["eb"]
    both = [(0.62 * cov, z["s95"]), (0.5, z["r"]), (0.62 * cov, z["mb"]), (0.5, eb)]
    call = sched_old(clip, it, (z["r"] + eb) / 2, TAU); unif = sched_uniform(clip, call.mean())
    ev = sum(w * v for w, v in both) / sum(w for w, _ in both)
    g1 = ld1(ds, lab, clip, "/home/user/vad/output/vlm_scores/gem1x_%s.json" % ds)
    g2 = np.load("/home/user/vad/cdf/gem_%s.npz" % ds)["p"]
    q2 = z["p"].astype(float); q1 = q1_of(z, ds, lab, clip)
    print("== UBnormal  frames %d  anomalous %.1f%%  calls %.2f%%  codec evidence alone AUC %.4f" % (len(lab), 100 * lab.mean(), 100 * call.mean(), auc(lab, cm(ev, clip))), flush=True)
    for nm, s1, s2 in (("Gemma", g1, g2), ("Qwen", q1, q2)):
        r1, r2 = cm(s1, clip), cm(s2, clip)
        h2 = hold_calls(s2, clip, call); c2, k2 = fuse_g(h2, both, "switched")
        h1 = hold_calls(s1, clip, call); c1, k1 = fuse_g(h1, both, "switched")
        hu = hold_calls(s2, clip, unif); cu = fuse_g(hu, both, "switched")[0]
        print("-- %s" % nm, flush=True)
        print("   distinct score values 1x %d  2x %d ; raw AUC 1x %.4f 2x %.4f" % (len(np.unique(s1)), len(np.unique(s2)), auc(lab, s1), auc(lab, s2)), flush=True)
        print("   ref 1x every frame   AUC %.4f" % auc(lab, r1), flush=True)
        print("   step 1x->2x (every)  %s" % cmp(lab, clip, r2, r1), flush=True)
        print("   step every->held 2x  %s" % cmp(lab, clip, h2, r2), flush=True)
        print("   step held->CoDEF 2x  %s" % cmp(lab, clip, c2, h2), flush=True)
        print("   total CoDEF2x-ref1x  %s" % cmp(lab, clip, c2, r1), flush=True)
        print("   CoDEF on 1x calls    AUC %.4f  vs ref1x %s ; held1x %.4f" % (auc(lab, c1), cmp(lab, clip, c1, r1), auc(lab, h1)), flush=True)
        print("   uniform same rate    CoDEF %.4f  trigger-uniform %s" % (auc(lab, cu), cmp(lab, clip, c2, cu)), flush=True)
        k, rho, g = gate_stats(h2, both)
        conf = ((h2 < 0.1) | (h2 > 0.9)).mean()
        print("   kappa %.3f rho %.3f  mean gate %.3f  gate>0.5 %.1f%%  confident q (<.1|>.9) %.1f%%  mean q normal %.3f anomalous %.3f" % (
            k, rho, g.mean(), 100 * (g > 0.5).mean(), 100 * conf, h2[lab == 0].mean(), h2[lab == 1].mean()), flush=True)
        # gate on normal vs anomalous: where codec can act
        print("   mean gate normal %.3f anomalous %.3f ; evidence normal %.3f anomalous %.3f" % (g[lab == 0].mean(), g[lab == 1].mean(), ev[lab == 0].mean(), ev[lab == 1].mean()), flush=True)
        # boundary analysis
        bd = np.zeros(len(lab), bool)
        for kk in np.unique(clip):
            i = np.where(clip == kk)[0]; ch = np.where(np.diff(lab[i]) != 0)[0]
            for c in ch: bd[i[max(0, c - 15):c + 17]] = True
        print("   boundary frames %.1f%%: ref %.4f held %.4f CoDEF %.4f | interior ref %.4f held %.4f CoDEF %.4f" % (
            100 * bd.mean(), sub_auc(lab, r1, bd), sub_auc(lab, h2, bd), sub_auc(lab, c2, bd), sub_auc(lab, r1, ~bd), sub_auc(lab, h2, ~bd), sub_auc(lab, c2, ~bd)), flush=True)
        # per-clip influence on the CoDEF - ref gap: remove each clip, recompute gap
        base = auc(lab, c2) - auc(lab, r1); infl = []
        for kk in np.unique(clip):
            m = clip != kk; infl.append((auc(lab[m], c2[m]) - auc(lab[m], r1[m]) - base, int(kk), int(lab[clip == kk].sum()), int((clip == kk).sum())))
        infl.sort()
        print("   gap %.4f ; clips whose removal raises the gap most (Δgap, clip, anom frames, frames):" % base, flush=True)
        for x in infl[-6:][::-1]: print("      %+.4f clip %d  %d/%d" % x, flush=True)
        top = [x[1] for x in infl[-10:]]; m = ~np.isin(clip, top)
        print("   gap without top-10 clips %.4f" % (auc(lab[m], c2[m]) - auc(lab[m], r1[m])), flush=True)
print("GDIAG DONE", flush=True)
