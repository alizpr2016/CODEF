"""eta = speed-up x (AUC - 0.5)/(AUC_ref - 0.5) with a paired clip bootstrap (2000, seed 0) of the skill ratio; speed-up
held at its cost-model estimate.  Qwen3-VL and Gemma-4, five sets; reference = same VLM at 1x on every frame."""
import json, numpy as np
src = open("/home/user/vad/paper19.py").read(); exec(src[:src.index("PART = ")])
SPD = {"q": {"ped2": 9.051, "sh": 7.397, "ub": 7.617, "av": 6.727, "nw": 5.331},
       "g": {"ped2": 10.928, "sh": 8.549, "ub": 7.011, "av": 7.712, "nw": 6.748}}
def gem1x(ds, lab, clip):
    if ds == "nw":
        g = []
        for ci, (n, T) in enumerate(json.load(open("/home/user/vad/nwpu/nw_order.json"))):
            m = int((clip == ci).sum()); g += json.load(open("/home/user/vad/nwpu/vlm_gemma1x/%s.json" % n))["scores"][:m]
        return np.array(g, float)
    res = json.load(open("/home/user/vad/output/vlm_scores/gem1x_%s.json" % ds)); g = np.full(len(lab), np.nan)
    for k in np.unique(clip):
        i = np.where(clip == k)[0]
        for n in range(len(i)): g[i[n]] = res["%d:%d" % (k, n)]
    return g
for ds in ("ped2", "sh", "ub", "av", "nw"):
    z = load(ds); lab, clip, cov, it, eb = z["lab"], z["clip"], float(z["cov"]), z["it"], z["eb"]
    both = [(0.62 * cov, z["s95"]), (0.5, z["r"]), (0.62 * cov, z["mb"]), (0.5, eb)]
    call = sched_old(clip, it, (z["r"] + eb) / 2, TAU)
    G = np.load("/home/user/vad/cdf/gem_%s.npz" % ds); assert (G["lab"] == lab).all()
    for vm, p, ref in (("q", z["p"], cm(q1_of(z, ds, lab, clip), clip)), ("g", G["p"], cm(gem1x(ds, lab, clip), clip))):
        s, k = fuse_g(hold_calls(p.astype(float), clip, call), both, "switched")
        R = (auc(lab, s) - .5) / (auc(lab, ref) - .5)
        rng = np.random.default_rng(0); cl = np.unique(clip); ix = {c: np.where(clip == c)[0] for c in cl}; d = []
        for _ in range(2000):
            i = np.concatenate([ix[c] for c in rng.choice(cl, len(cl))]); d.append((auc(lab[i], s[i]) - .5) / (auc(lab[i], ref[i]) - .5))
        lo, hi = np.percentile(d, [2.5, 97.5]); sp = SPD[vm][ds]
        print("%s %-5s AUC %.4f ref %.4f  skill ratio %.3f [%.3f,%.3f]  speed-up %.2f  eta %.1f [%.1f,%.1f]" % (
            vm, ds, auc(lab, s), auc(lab, ref), R, lo, hi, sp, sp * R, sp * lo, sp * hi), flush=True)
print("ETA2 DONE", flush=True)
