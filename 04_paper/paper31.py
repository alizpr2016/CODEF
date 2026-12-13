"""Final numbers for the letter (row 31 = sparse CoDEF-R): VLM on every 16th frame (I-frames and GOP mid-points,
score held), region-level codec evidence on every frame, switched gate.  AUC, AP, paired clip bootstrap
2000 resamples (seed 0), kappa.  Qwen3-VL (2x, plus 1x) and Gemma-4 (2x)."""
import json, os, numpy as np
src = open("/home/user/vad/fill1x.py").read(); exec(src[:src.index("def mode_count")])
ap_ = None
try:
    from sklearn.metrics import average_precision_score as ap_
except Exception: pass
def AP(y, s):
    if ap_ is not None: return ap_(y, s)
    o = np.argsort(-s, kind="mergesort"); y = np.asarray(y)[o]; tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(1, y.sum()))
def boot2(lab, clip, s, b, n=2000):
    rng = np.random.default_rng(0); cl = np.unique(clip); ix = {k: np.where(clip == k)[0] for k in cl}; d = []
    for _ in range(n):
        i = np.concatenate([ix[k] for k in rng.choice(cl, len(cl))]); d.append(auc(lab[i], s[i]) - auc(lab[i], b[i]))
    return np.percentile(d, [2.5, 97.5])
def kappa(q, parts):
    c = sum(w * v for w, v in parts) / sum(w for w, _ in parts); hi, lo = q > .9, q < .1
    return auc(np.r_[np.ones(hi.sum()), np.zeros(lo.sum())], np.r_[c[hi], c[lo]]) if min(hi.sum(), lo.sum()) >= 20 else 0.5
for ds in ("ped2", "sh", "ub", "av"):
    z = load(ds); lab, clip, cov, it, eb = z["lab"], z["clip"], float(z["cov"]), z["it"], z["eb"]
    old = [(0.62 * cov, z["s95"]), (0.5, z["r"])]; reg = [(0.62 * cov, z["mb"]), (0.5, eb)]
    c16 = sched_hybrid(clip, it, eb, 99, 16); cI = sched_adapt(clip, it, eb, 99, True)
    vl = [("Qwen 2x", z["p"])]
    if z["has1"].astype(bool).all(): vl.append(("Qwen 1x", z["p1"]))
    else:
        f = "/home/user/vad/output/vlm_scores/fill1x_%s.json" % ds
        if os.path.exists(f):
            res = json.load(open(f)); q1 = np.full(len(lab), np.nan)
            for k in np.unique(clip):
                i = np.where(clip == k)[0]
                for n in range(len(i)):
                    x = res.get("%d:%d" % (k, n))
                    if x is not None: q1[i[n]] = x
            assert not np.isnan(q1[c16]).any(); vl.append(("Qwen 1x sparse-only", np.nan_to_num(q1, nan=0.5)))
    g = "/home/user/vad/cdf/gem_%s.npz" % ds
    if os.path.exists(g):
        G = np.load(g); assert len(G["p"]) == len(lab) and (G["lab"] == lab).all(); vl.append(("Gemma 2x", G["p"]))
    print("== %s  frames %d  clips %d  VLM calls (1 in 16) %.2f%%  I-frames %.2f%%" % (NM[ds], len(lab), len(np.unique(clip)), 100 * c16.mean(), 100 * cI.mean()), flush=True)
    for vn, p in vl:
        full = cm(p, clip); rows = []
        if not vn.endswith("sparse-only"):
            rows += [("Frozen VLM, every frame", full, None), ("CoDEF (frame-level), every frame", gate_fuse(full, old), old),
                     ("CoDEF-R (region), every frame", gate_fuse(full, reg), reg)]
        hp = hold_calls(p, clip, c16); hI = hold_calls(p, clip, cI)
        rows += [("VLM 1/16, held", hp, None), ("VLM 1/16, held, 7-frame mean", cm(hp, clip), None),
                 ("Sparse CoDEF-R (1/16 + region)  [row 31]", gate_fuse(hp, reg), reg),
                 ("Sparse CoDEF (1/16 + frame-level)", gate_fuse(hp, old), old),
                 ("I-frames 1/32 + region  [row 11]", gate_fuse(hI, reg), reg)]
        print("  -- %s" % vn, flush=True)
        main = gate_fuse(hp, reg)
        for name, s, parts in rows:
            t = "   %-44s AUC %.4f  AP %.4f" % (name, auc(lab, s), AP(lab, s))
            if parts is not None: t += "  kappa %.3f" % kappa(s if False else (full if "every" in name else (hp if "1/16" in name else hI)), parts)
            if not vn.endswith("sparse-only") and name != "Frozen VLM, every frame":
                d = boot2(lab, clip, s, full); t += "  vs VLM %+.4f [%+.4f,%+.4f]" % (auc(lab, s) - auc(lab, full), d[0], d[1])
            if name.startswith("VLM 1/16, held,") or name.startswith("CoDEF-R (region), every") or name.startswith("I-frames"):
                d = boot2(lab, clip, main, s); t += "  row31 minus this %+.4f [%+.4f,%+.4f]" % (auc(lab, main) - auc(lab, s), d[0], d[1])
            print(t, flush=True)
        if vn == "Qwen 1x sparse-only":
            d = boot2(lab, clip, main, cm(z["p"], clip)); print("   row31 at 1x vs Qwen 2x every frame %+.4f [%+.4f,%+.4f]" % (auc(lab, main) - auc(lab, cm(z["p"], clip)), d[0], d[1]), flush=True)
print("PAPER31 DONE", flush=True)
