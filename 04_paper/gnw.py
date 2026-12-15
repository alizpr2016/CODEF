"""Gemma-4 on NWPU-42 against Gemma at 1x every frame; plus AP intervals of Gemma rows on UBnormal and NWPU."""
import json, numpy as np
src = open("/home/user/vad/paper19.py").read(); exec(src[:src.index("PART = ")])
NM["nw"] = "NWPU-42"
def apci(lab, clip, s, b, B=2000):
    rng = np.random.default_rng(0); cl = np.unique(clip); idx = {c: np.where(clip == c)[0] for c in cl}; d = []
    for _ in range(B):
        i = np.concatenate([idx[c] for c in rng.choice(cl, len(cl))])
        if 0 < lab[i].mean() < 1: d.append(AP(lab[i], s[i]) - AP(lab[i], b[i]))
    return "%+.4f [%+.4f,%+.4f]" % (AP(lab, s) - AP(lab, b), np.percentile(d, 2.5), np.percentile(d, 97.5))
for ds in ("nw", "ub"):
    z = load(ds); lab, clip, cov, it, eb = z["lab"], z["clip"], float(z["cov"]), z["it"], z["eb"]
    if ds == "nw":
        order = json.load(open("/home/user/vad/nwpu/nw_order.json")); g1 = []
        for ci, (n, T) in enumerate(order):
            m = int((clip == ci).sum()); J = json.load(open("/home/user/vad/nwpu/vlm_gemma1x/%s.json" % n))
            assert J["frames"] >= m, n; g1 += J["scores"][:m]
        g1 = np.array(g1, float)
    else:
        res = json.load(open("/home/user/vad/output/vlm_scores/gem1x_ub.json")); g1 = np.full(len(lab), np.nan)
        for k in np.unique(clip):
            i = np.where(clip == k)[0]
            for n in range(len(i)): g1[i[n]] = res["%d:%d" % (k, n)]
    G = np.load("/home/user/vad/cdf/gem_%s.npz" % ds); assert (G["lab"] == lab).all(); p2 = G["p"]
    both = [(0.62 * cov, z["s95"]), (0.5, z["r"]), (0.62 * cov, z["mb"]), (0.5, eb)]
    call = sched_old(clip, it, (z["r"] + eb) / 2, TAU)
    v1, v2 = cm(g1, clip), cm(p2, clip); hp = hold_calls(p2, clip, call); main, k = fuse_g(hp, both, "switched")
    print("== %s  calls %.2f%%  kappa %.3f" % (NM[ds], 100 * call.mean(), k), flush=True)
    print("   Gemma 1x every frame (reference)  AUC %.4f  AP %.4f" % (auc(lab, v1), AP(lab, v1)), flush=True)
    for name, s in (("Gemma 2x every frame", v2), ("Gemma 2x held", hp), ("CoDEF (Gemma 2x)", main)):
        print("   %-24s AUC %.4f AP %.4f  vs ref AUC %s  AP %s" % (name, auc(lab, s), AP(lab, s), cmp(lab, clip, s, v1), apci(lab, clip, s, v1)), flush=True)
    print("   CoDEF minus held  AUC %s  AP %s" % (cmp(lab, clip, main, hp), apci(lab, clip, main, hp)), flush=True)
print("GNW DONE", flush=True)
