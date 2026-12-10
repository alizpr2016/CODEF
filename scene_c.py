"""Exploratory gate design.  Agreement-based reliability, no labels:
kappa = AUC of the codec score separating frames the VLM is sure are anomalous (pb>0.9)
from frames it is sure are normal (pb<0.1), on the unlabeled test stream; rel = max(0, 2*kappa-1).
Gates: A = 1-|2p-1| (CoDEF);  OPEN = max(A, rel*(1-p));  MIX = rel + (1-rel)*A.
rel is computed per dataset and per scene."""
import os, sys, numpy as np
src = open("/home/user/vad/adaptive_gate.py").read().split("# Ped2")[0]
ag = {}; exec(compile(src, "ag", "exec"), ag)
v4, auc, vf = ag["v4"], ag["auc"], ag["vf"]
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
def boot(lab, clip, fs, base):
    rng = np.random.default_rng(0); cl = np.unique(clip); idx = {c: np.where(clip == c)[0] for c in cl}
    D = {k: [] for k in fs}
    for _ in range(NB):
        i = np.concatenate([idx[c] for c in rng.choice(cl, len(cl))]); b = auc(lab[i], base[i])
        for k, f in fs.items(): D[k].append(auc(lab[i], f[i]) - b)
    return {k: np.percentile(v, [2.5, 97.5]) for k, v in D.items()}
def rel_of(pb, c, mask):
    hi, lo = mask & (pb > .9), mask & (pb < .1)
    if hi.sum() < 20 or lo.sum() < 20: return 0.0, float("nan")
    k = auc(np.r_[np.ones(hi.sum()), np.zeros(lo.sum())], np.r_[c[hi], c[lo]])
    return max(0.0, 2 * k - 1), k
COV = 1.0
def run(name, lab, clip, pb, num, den, scene):
    lab = lab.astype(bool); c = num / den
    gA = 1 - np.abs(2 * pb - 1)
    f = lambda g: (0.75 * pb + g * num) / (0.75 + g * den)
    rd, kd = rel_of(pb, c, np.ones_like(lab)); rd = rd * COV
    rs = np.zeros_like(pb); info = []
    for s in np.unique(scene):
        m = scene == s; r, k = rel_of(pb, c, m); rs[m] = r * COV; info.append("%s:%.2f" % (s, k))
    print("\n== %s  dataset kappa %.3f -> rel %.3f" % (name, kd, rd))
    print("   per-scene kappa", " ".join(info))
    fs = {"C dataset": f(np.maximum(gA, rd * (1 - pb))), "C per-scene": f(np.maximum(gA, rs * (1 - pb)))}
    ci = boot(lab, clip, fs, pb)
    print("   %-16s AUC %.4f" % ("VLM", auc(lab, pb)))
    for k, s in fs.items():
        print("   %-16s AUC %.4f  %+.4f [%+.4f, %+.4f]" % (k, auc(lab, s), auc(lab, s) - auc(lab, pb), *ci[k]), flush=True)
def parts(tr, trclip, te, teclip, p):
    cov, z = vf.prep(tr, trclip, te, teclip)
    pb = v4.causal_mean(p, teclip, 7)
    bs = v4.causal_mean(z["s95"], teclip, 7); br = v4.causal_mean(z["r"], teclip, 7)
    a = 0.62 * cov; return pb, a * bs + 0.5 * br, a + 0.5
import glob, json
H = os.path.expanduser("~")
tr, trclip, te, teclip, p, lab = v4.run_ped2()
pb, n_, d_ = parts(tr, trclip, te, teclip, p); COV = (d_ - 0.5) / 0.62; run("Ped2", lab, teclip, pb, n_, d_, np.zeros(len(pb), int))
tr, trclip, te, teclip, p, lab = vf.load_sh()
segs = sorted(json.load(open(f"{H}/ds/shtech_official/segments.json")), key=lambda s: s["clip_index"])
sc = np.array([segs[c]["clip"].split("_")[0] for c in teclip])
pb, n_, d_ = parts(tr, trclip, te, teclip, p); COV = (d_ - 0.5) / 0.62; run("ShanghaiTech", lab, teclip, pb, n_, d_, sc)
usrc = open("/home/user/vad/ub_eval.py").read().split("q = np.clip(pb")[0]
os.chdir("/home/user/vad"); ub = {}; exec(compile(usrc, "ub", "exec"), ub)
usc = np.array([ub["order"][c][0].split("_")[2] for c in ub["teclip"]])
COV = ub["a"] / 0.62; run("UBnormal", ub["lab"], ub["teclip"], ub["pb"], ub["a"] * ub["bs"] + 0.5 * ub["br"], ub["a"] + 0.5, usc)
