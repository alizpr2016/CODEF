"""Confidence-gated fusion, fixed before looking at results.

Primary rule (A, parameter-free): per-frame codec weight is scaled by
    g_t = 1 - |2 * pb_t - 1|
where pb_t is the smoothed VLM probability.  The codec cues count fully when the
VLM is unsure (pb ~ 0.5) and vanish when it is confident (pb ~ 0 or 1).
Secondary (B): g_t = binary entropy of pb_t in bits.
W, ws, wr frozen at the paper's Ped2-selected values (7, 0.62, 0.50).
Calibration: global training ECDF (paper); per-scene ECDF shown as a second line.
No test labels are used by any rule."""
import glob, importlib.util, os, sys, json
import numpy as np

H = os.path.expanduser("~")
spec = importlib.util.spec_from_file_location("vf", f"{H}/v4final.py")
vf = importlib.util.module_from_spec(spec)
_o = sys.stdout; sys.stdout = open(os.devnull, "w"); spec.loader.exec_module(vf); sys.stdout = _o
v4, auc = vf.v4, vf.auc
W, WS, WR = 7, 0.62, 0.50


def gates(pb):
    q = np.clip(pb, 1e-6, 1 - 1e-6)
    return {"A 1-|2p-1|": 1 - np.abs(2 * pb - 1),
            "B entropy": -(q * np.log2(q) + (1 - q) * np.log2(1 - q))}


def fuse(p, z, teclip, cov, g=None):
    pb = v4.causal_mean(p, teclip, W)
    bs = v4.causal_mean(z["s95"], teclip, W); br = v4.causal_mean(z["r"], teclip, W)
    a = WS * cov; b = WR
    if g is None:
        g = np.ones_like(pb)
    return pb, (0.75 * pb + g * (a * bs + b * br)) / (0.75 + g * (a + b))


def boot(lab, teclip, f, base, n=1000):
    rng = np.random.default_rng(0); cl = np.unique(teclip); d = []
    for _ in range(n):
        pick = rng.choice(cl, size=len(cl), replace=True)
        idx = np.concatenate([np.where(teclip == c)[0] for c in pick])
        d.append(auc(lab[idx], f[idx]) - auc(lab[idx], base[idx]))
    return np.percentile(d, [2.5, 97.5])


def evaluate(name, tr, trclip, te, teclip, p, lab, zs_list, scene=None):
    cov, zg = vf.prep(tr, trclip, te, teclip)
    print("\n=== %s  (%d frames, %d clips, coverage %.2f) ===" % (name, len(lab), len(np.unique(teclip)), cov))
    for ztag, z in [("global ECDF", zg)] + [(t, f(zg)) for t, f in zs_list]:
        pb, fixed = fuse(p, z, teclip, cov)
        res = [("VLM alone", pb), ("CoDEF fixed", fixed)]
        for gt, g in gates(pb).items():
            res.append(("gate " + gt, fuse(p, z, teclip, cov, g)[1]))
        print("  [%s]" % ztag)
        for tag, f in res:
            line = "    %-20s AUC %.4f" % (tag, auc(lab, f))
            if tag != "VLM alone":
                lo, hi = boot(lab, teclip, f, pb)
                line += "   vs VLM %+.4f [%+.4f, %+.4f]" % (auc(lab, f) - auc(lab, pb), lo, hi)
            print(line, flush=True)
        if scene is not None and ztag == "global ECDF":
            gA = fuse(p, z, teclip, cov, gates(pb)["A 1-|2p-1|"])[1]
            worse = 0; tot = 0
            print("    scene   VLM    fixed   gateA")
            for sc in sorted(set(scene)):
                m = scene == sc
                if len(set(lab[m])) < 2:
                    continue
                a0, a1, a2 = auc(lab[m], pb[m]), auc(lab[m], fixed[m]), auc(lab[m], gA[m])
                tot += 1; worse += a2 < a0
                print("    %s    %.4f  %.4f  %.4f" % (sc, a0, a1, a2))
            print("    gate A below VLM in %d of %d scenes" % (worse, tot))


# Ped2
evaluate("Ped2", *v4.run_ped2(), [])

# ShanghaiTech
tr, trclip, te, teclip, p, lab = vf.load_sh()
trtags = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{H}/ds/v4/sh_train/*.npz"))
segs = sorted(json.load(open(f"{H}/ds/shtech_official/segments.json")), key=lambda s: s["clip_index"])
tr_scene = np.array([trtags[c].split("_")[0] for c in trclip])
te_scene = np.array([segs[c]["clip"].split("_")[0] for c in teclip])


def per_scene(zg):
    z = dict(zg)
    for k in ("s95", "r"):
        z[k] = zg[k].copy()
        for sc in set(te_scene):
            mt, mr = te_scene == sc, tr_scene == sc
            if mr.sum() >= 50:
                z[k][mt] = v4.ecdf_apply(v4.ecdf_fit(tr[k][mr]), te[k][mt])
    return z


evaluate("ShanghaiTech", tr, trclip, te, teclip, p, lab, [("per-scene ECDF", per_scene)], te_scene)
