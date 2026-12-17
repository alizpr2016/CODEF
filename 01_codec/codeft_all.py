"""Every experiment re-run with the switched CoDEF gate g = max{1-|2p-1|, rho_T (1-p)}, rho = max(0, 2k-1) (continuous, no threshold).
g = max{1-|2p-1|, (2k-1) c_s (1-p)}.  usage: codefc_all.py ablate|qp|gop|perm|sens"""
import glob, importlib.util, json, os, sys
import numpy as np
H = os.path.expanduser("~")
def _load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s)
    o = sys.stdout; sys.stdout = open(os.devnull, "w"); s.loader.exec_module(m); sys.stdout = o; return m
v4 = _load("v4", f"{H}/v4eval.py"); vf = _load("vf", f"{H}/v4final.py")
auc, ap, cm = v4.auc, v4.ap, v4.causal_mean
def kappa(c, pb, t=0.9):
    hi, lo = pb > t, pb < 1 - t
    if min(hi.sum(), lo.sum()) < 20: return 0.5
    return auc(np.r_[np.ones(hi.sum()), np.zeros(lo.sum())], np.r_[c[hi], c[lo]])
def codef(pb, parts, cov, mode="T", t=0.9):
    """parts: list of (weight, averaged ECDF channel). returns score, kappa, rho"""
    if not parts: return pb, np.nan, np.nan
    num = sum(w * v for w, v in parts); den = sum(w for w, _ in parts)
    k = kappa(num / den, pb, t); r = max(0.0, 2 * k - 1)
    gA = 1 - np.abs(2 * pb - 1)
    g = {"C": np.maximum(gA, r * cov * (1 - pb)), "U": gA, "R": np.maximum(gA, r * (1 - pb)),
         "1": np.ones_like(pb), "T": np.maximum(gA, max(0.0, 2 * k - 1) * (1 - pb))}[mode]
    return (0.75 * pb + g * num) / (0.75 + g * den), k, r
def boot(lab, clip, s, b, n=2000):
    rng = np.random.default_rng(0); cl = np.unique(clip); ix = {k: np.where(clip == k)[0] for k in cl}
    d = []
    for _ in range(n):
        i = np.concatenate([ix[k] for k in rng.choice(cl, len(cl))]); d.append(auc(lab[i], s[i]) - auc(lab[i], b[i]))
    return np.percentile(d, [2.5, 97.5])
def load(ds):
    if ds == "ped2": return v4.run_ped2()
    if ds == "sh": return vf.load_sh()
    path = "/home/user/vad/ub_eval.py" if ds == "ub" else "/home/user/vad/av/av_eval.py"
    src = open(path).read()
    src = src.split("q = np.clip(pb")[0] if ds == "ub" else src.split("cov, z = vf.prep")[0]
    cwd = os.getcwd(); os.chdir("/home/user/vad"); g = {}; exec(compile(src, ds, "exec"), g); os.chdir(cwd)
    return g["tr"], g["trclip"], g["te"], g["teclip"], g["p"], g["lab"]
NAMES = {"ped2": "Ped2", "sh": "ShanghaiTech", "ub": "UBnormal", "av": "Avenue"}
def channels(ds, w=7):
    tr, trclip, te, clip, p, lab = load(ds)
    cov, z = vf.prep(tr, trclip, te, clip)
    pb = cm(p, clip, w); b = {k: cm(v, clip, w) for k, v in z.items()}
    return lab, clip, p, pb, b, cov, z
task = sys.argv[1]
if task == "ablate":
    for ds in ("ped2", "sh", "ub", "av"):
        lab, clip, p, pb, b, cov, z = channels(ds)
        print("== %s  VLM AUC %.4f AP %.4f  c_s %.2f" % (NAMES[ds], auc(lab, pb), ap(lab, pb), cov), flush=True)
        rows = [("raw motion (no POC norm.)", [(0.62 * cov, b["s95_raw"])]),
                ("motion s", [(0.62 * cov, b["s95"])]), ("coefficients r", [(0.5, b["r"])]),
                ("s + r", [(0.62 * cov, b["s95"]), (0.5, b["r"])])]
        for name, parts in rows:
            for mode in ("1", "U", "R", "C", "T"):
                s, k, r = codef(pb, parts, cov, mode)
                ci = boot(lab, clip, s, pb, 1000)
                print("   %-26s gate %s  AUC %.4f AP %.4f  vs VLM %+.4f [%+.4f, %+.4f]  kappa %.3f" %
                      (name, mode, auc(lab, s), ap(lab, s), auc(lab, s) - auc(lab, pb), ci[0], ci[1], k), flush=True)
elif task == "sens":
    for ds in ("ped2", "sh", "ub", "av"):
        tr, trclip, te, clip, p, lab = load(ds); cov, z = vf.prep(tr, trclip, te, clip)
        out = []
        for w in (1, 3, 7, 11, 15):
            pb = cm(p, clip, w); b = {k: cm(v, clip, w) for k, v in z.items()}
            s, k, r = codef(pb, [(0.62 * cov, b["s95"]), (0.5, b["r"])], cov)
            out.append("W%d %+.4f" % (w, auc(lab, s) - auc(lab, pb)))
        pb = cm(p, clip, 7); b = {k: cm(v, clip, 7) for k, v in z.items()}
        for t in (0.8, 0.9, 0.95):
            s, k, r = codef(pb, [(0.62 * cov, b["s95"]), (0.5, b["r"])], cov, t=t)
            out.append("t%.2f %+.4f(k%.3f)" % (t, auc(lab, s) - auc(lab, pb), k))
        g = []
        for ms in (0.25, 0.5, 0.75, 1.0, 1.25):
            for wr in (0.125, 0.25, 0.5, 0.75, 1.0):
                s, k, r = codef(pb, [(0.62 * ms * cov, b["s95"]), (wr, b["r"])], cov)
                g.append(auc(lab, s) - auc(lab, pb))
        print("== %s  %s | 25 weight settings: min %+.4f max %+.4f  negatives %d" %
              (NAMES[ds], "  ".join(out), min(g), max(g), sum(x < 0 for x in g)), flush=True)
elif task == "perm":
    lab, clip, p, pb, b, cov, z = channels("sh")
    s0, _, _ = codef(pb, [(0.62 * cov, b["s95"]), (0.5, b["r"])], cov); a0 = auc(lab, s0)
    rng = np.random.default_rng(1); res = {}
    for ch in ("r", "s95"):
        cnt = 0; vals = []
        for it in range(999):
            zz = z[ch].copy()
            for k in np.unique(clip):
                ix = np.where(clip == k)[0]; nb = len(ix) // 8
                if nb < 2: continue
                blocks = ix[:nb * 8].reshape(nb, 8)
                zz[blocks.ravel()] = zz[blocks[rng.permutation(nb)].ravel()]
            bb = dict(b); bb[ch] = cm(zz, clip, 7)
            s, _, _ = codef(pb, [(0.62 * cov, bb["s95"]), (0.5, bb["r"])], cov)
            a = auc(lab, s); vals.append(a); cnt += a >= a0
        print("ShT permute %-4s 8-frame blocks within clip: CoDEF %.4f -> mean %.4f  p=%.3f" %
              (ch, a0, np.mean(vals), (cnt + 1) / 1000), flush=True)
elif task in ("qp", "gop"):
    segs = sorted(json.load(open(f"{H}/qpsweep/qp27/segments.json")), key=lambda s: s["clip_index"])
    ORDER = [("clip%03d" % s["clip_index"], s["count"]) for s in segs]
    r = json.load(open(f"{H}/rep_sel_1.json"))["image"]
    VM = dict(zip(r["keys"], r["scores"])); LM = dict(zip(r["keys"], r["labels"]))
    cfgs = [("QP%d" % q, f"{H}/ds/v4qp/qp{q}") for q in (22, 27, 32, 35, 37, 42)] if task == "qp" else \
           [(t, f"{H}/ds/v4gop/{t}") for t in ("hierB_k8", "hierB_k32", "ldP_k32")]
    sizes = json.load(open(f"{H}/ds/v4qp/sizes.json")) if task == "qp" else {}
    for name, base in cfgs:
        te, teclip = v4.collect(base + "_test", ORDER); tr, trclip = v4.collect(base + "_train")
        keys = []
        for ci, s in enumerate(segs): keys += ["%d:%d" % (s["clip_index"], i) for i in range((teclip == ci).sum())]
        keep = np.array([i for i, k in enumerate(keys) if k in VM])
        p = np.array([VM[keys[i]] for i in keep]); lab = np.array([LM[keys[i]] for i in keep])
        te = {k: v[keep] for k, v in te.items()}; clip = teclip[keep]
        cov, z = vf.prep(tr, trclip, te, clip)
        pb = cm(p, clip, 7); b = {k: cm(v, clip, 7) for k, v in z.items()}
        for lbl, key in (("norm", "s95"), ("raw", "s95_raw")):
            if task == "qp" and lbl == "raw": continue
            out = []
            for mode in ("1", "U", "C", "T"):
                s, k, rr = codef(pb, [(0.62 * cov, b[key]), (0.5, b["r"])], cov, mode)
                out.append("%s %+.4f" % (mode, auc(lab, s) - auc(lab, pb)))
            s, k, rr = codef(pb, [(0.62 * cov, b[key]), (0.5, b["r"])], cov, "T"); ci = boot(lab, clip, s, pb, 1000)
            print("%-10s %-4s VLM %.4f CoDEF %.4f gain %+.4f [%+.4f,%+.4f] kappa %.3f c_s %.2f | %s | MB %s" %
                  (name, lbl, auc(lab, pb), auc(lab, s), auc(lab, s) - auc(lab, pb), ci[0], ci[1], k, cov,
                   " ".join(out), sizes.get(name[2:], "-")), flush=True)
print("TASK DONE", task)
