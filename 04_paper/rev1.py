"""Reviewer requests on stored scores (no new VLM calls):
 A  CoDEF vs the held VLM on the same calls (no codec evidence): paired AUC and AP.
 B  kappa estimated only from earlier clips (online) vs whole-stream kappa vs uncertainty only;
    bootstrap with kappa re-estimated inside every resample.
 C  GOP-phase ratio of frame motion before / after reference-distance normalisation (Ped2 grids).
usage: python3 rev1.py A|B|C"""
import glob, os, sys
import numpy as np
src = open("/home/user/vad/paper19.py").read(); exec(src[:src.index("PART = ")])
task = sys.argv[1]
B = 2000

def apf(l, s):
    o = np.argsort(-s, kind="mergesort"); l = l[o]; tp = np.cumsum(l)
    return float((tp[l == 1] / (np.flatnonzero(l == 1) + 1)).mean())

def boot2(lab, clip, s, b, fn):
    rng = np.random.default_rng(0); cl = np.unique(clip); ix = {k: np.where(clip == k)[0] for k in cl}; d = []
    for _ in range(B):
        i = np.concatenate([ix[k] for k in rng.choice(cl, len(cl))])
        if 0 < lab[i].mean() < 1: d.append(fn(lab[i], s[i]) - fn(lab[i], b[i]))
    return np.percentile(d, [2.5, 97.5])

def fuse_rho(q, parts, rho):
    num = sum(w * v for w, v in parts); den = sum(w for w, _ in parts)
    g = np.maximum(1 - np.abs(2 * q - 1), rho * (1 - q))
    return (0.75 * q + g * num) / (0.75 + g * den)

def rho_of(k): return (2 * k - 1) if k >= 0.62 else 0.0
def both_m(parts, m): return [(w, v[m]) for w, v in parts]

if task in ("A", "B"):
    for ds in ("ped2", "sh", "ub", "av"):
        z = load(ds); lab, clip, cov, it, eb = z["lab"], z["clip"], float(z["cov"]), z["it"], z["eb"]
        call = sched_old(clip, it, (z["r"] + eb) / 2, TAU)
        q1 = q1_of(z, ds, lab, clip); v1 = cm(q1, clip); hp = hold_calls(z["p"], clip, call)
        both = [(0.62 * cov, z["s95"]), (0.5, z["r"]), (0.62 * cov, z["mb"]), (0.5, eb)]
        main, k = fuse_g(hp, both, "switched")
        print("== %s  ref %.4f  CoDEF %.4f  kappa %.3f" % (NM[ds], auc(lab, v1), auc(lab, main), k), flush=True)
        if task == "A":
            for nm, s in (("held VLM", hp), ("held VLM, 7-frame mean", cm(hp, clip))):
                ia, ip = boot2(lab, clip, main, s, auc), boot2(lab, clip, main, s, apf)
                print("   CoDEF minus %-24s AUC %.4f->%.4f %+.4f [%+.4f,%+.4f]   AP %.4f->%.4f %+.4f [%+.4f,%+.4f]" % (
                    nm, auc(lab, s), auc(lab, main), auc(lab, main) - auc(lab, s), ia[0], ia[1],
                    apf(lab, s), apf(lab, main), apf(lab, main) - apf(lab, s), ip[0], ip[1]), flush=True)
            ia, ip = boot2(lab, clip, main, v1, auc), boot2(lab, clip, main, v1, apf)
            print("   CoDEF minus ref 1x           AUC %+.4f [%+.4f,%+.4f]   AP %.4f->%.4f %+.4f [%+.4f,%+.4f]" % (
                auc(lab, main) - auc(lab, v1), ia[0], ia[1], apf(lab, v1), apf(lab, main),
                apf(lab, main) - apf(lab, v1), ip[0], ip[1]), flush=True)
        else:
            num = sum(w * v for w, v in both) / sum(w for w, _ in both)
            unc = fuse_rho(hp, both, 0.0)
            onl = np.empty(len(lab)); rhos = []
            cl = np.unique(clip)  # fixed order: official clip order
            for j, c in enumerate(cl):
                m = clip == c; past = np.isin(clip, cl[:j])
                kp = kappa(hp[past], both_m(both, past)) if past.any() else 0.5
                r = rho_of(kp); rhos.append(r); onl[m] = fuse_rho(hp[m], both_m(both, m), r)
            on_frac = np.mean(np.array(rhos) > 0)
            for nm, s in (("uncertainty only", unc), ("online kappa", onl), ("whole-stream kappa", main)):
                i = boot2(lab, clip, s, v1, auc)
                print("   %-20s AUC %.4f  vs ref %+.4f [%+.4f,%+.4f]" % (nm, auc(lab, s), auc(lab, s) - auc(lab, v1), i[0], i[1]), flush=True)
            print("   online: second term on in %.0f%% of clips, final rho %.3f" % (100 * on_frac, rhos[-1]), flush=True)
            # bootstrap with kappa re-estimated inside each resample
            rng = np.random.default_rng(0); ix = {c: np.where(clip == c)[0] for c in cl}; d = []
            for _ in range(B):
                i = np.concatenate([ix[c] for c in rng.choice(cl, len(cl))])
                if not 0 < lab[i].mean() < 1: continue
                pi = both_m(both, i); kk = kappa(hp[i], pi)
                d.append(auc(lab[i], fuse_rho(hp[i], pi, rho_of(kk))) - auc(lab[i], v1[i]))
            print("   kappa re-estimated per resample: vs ref [%+.4f,%+.4f]" % tuple(np.percentile(d, [2.5, 97.5])), flush=True)

if task == "C":
    H = "/home/user/vad/h"
    for L in (4, 5, 8):
        acc = {"raw": {}, "norm": {}}
        for f in sorted(glob.glob(f"{H}/ds/v4/ped2_test/*.npz")):
            d = np.load(f); poc = d["poc"]; it = np.asarray(d["intra"]).reshape(len(poc), -1).mean(1) > 0.95
            for key, nm in (("mv_raw", "raw"), ("mv", "norm")):
                a = np.asarray(d[key], np.float32).reshape(len(poc), -1)
                for t in range(len(poc)):
                    if it[t]: continue
                    v = a[t][a[t] > 0]
                    acc[nm].setdefault(int(poc[t]) % L, []).append(v.mean() if v.size else 0.0)
        for nm in ("raw", "norm"):
            m = {ph: np.mean(v) for ph, v in acc[nm].items()}
            print("L=%d %-4s phase means %s  max/min %.2f" % (L, nm, " ".join("%d:%.3f" % (p, m[p]) for p in sorted(m)),
                  max(m.values()) / min(m.values())), flush=True)
print("REV1 DONE", task, flush=True)
