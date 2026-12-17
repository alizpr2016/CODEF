"""Fully online agreement kappa_t: AUC of the codec term separating q>0.9 from q<0.1 over frames i<t only (stream in
dataset order), 0.5 until both groups hold 20 frames; refreshed every STEP frames; rho_t = max(0, 2 kappa_t - 1).
Compared with the whole-stream kappa and with the reference (paired clip bootstrap 2000).  Qwen3-VL and Gemma-4."""
import numpy as np
src = open("/home/user/vad/paper19.py").read(); exec(src[:src.index("PART = ")])
NM["nw"] = "NWPU-42"; STEP = 50
from scipy.stats import rankdata
def kfast(c, pos):
    r = rankdata(c); n1 = pos.sum(); n0 = len(c) - n1
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def fuse_rho_t(q, parts, rho_t):
    num = sum(w * v for w, v in parts); den = sum(w for w, _ in parts)
    g = np.maximum(1 - np.abs(2 * q - 1), rho_t * (1 - q)); return (0.75 * q + g * num) / (0.75 + g * den)
def gem1x(ds, lab, clip):
    import json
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
    cbar = sum(w * v for w, v in both) / sum(w for w, _ in both)
    call = sched_old(clip, it, (z["r"] + eb) / 2, TAU)
    G = np.load("/home/user/vad/cdf/gem_%s.npz" % ds)
    for vm, p, ref in (("Qwen", z["p"], cm(q1_of(z, ds, lab, clip), clip)), ("Gemma", G["p"], cm(gem1x(ds, lab, clip), clip))):
        hp = hold_calls(p.astype(float), clip, call); whole, k = fuse_g(hp, both, "switched")
        hi, lo = hp > 0.9, hp < 0.1; rho_t = np.zeros(len(lab)); kt = 0.5
        for t in range(len(lab)):
            if t % STEP == 0:
                m = hi[:t] | lo[:t]
                kt = kfast(cbar[:t][m], hi[:t][m]) if (hi[:t].sum() >= 20 and lo[:t].sum() >= 20) else 0.5
            rho_t[t] = max(0.0, 2 * kt - 1)
        s = fuse_rho_t(hp, both, rho_t)
        print("%-5s %-13s kappa whole %.3f final %.3f | AUC online %.4f whole %.4f ref %.4f | online-whole %s | online-ref %s" % (
            vm, NM[ds], k, kt, auc(lab, s), auc(lab, whole), auc(lab, ref), cmp(lab, clip, s, whole), cmp(lab, clip, s, ref)), flush=True)
print("ONLINEK DONE", flush=True)
