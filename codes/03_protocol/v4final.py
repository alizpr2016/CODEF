#!/usr/bin/env python3
"""Table I of the v4 draft, measured.

The causal protocol needs its own filter length: a centred 15-frame average has
a seven-frame half-width, and the trailing equivalent of that delay is a shorter
window, so the length is re-selected rather than carried over.  Selection is
two-fold clip-disjoint cross-validation on Ped2 -- the protocol the letter
already uses for its weights -- and the choice is then applied frozen to
ShanghaiTech, which takes no part in it.
"""
import csv, glob, importlib.util, itertools, json, os, sys
import numpy as np

H = os.path.expanduser("~")
spec = importlib.util.spec_from_file_location("v4", f"{H}/v4eval.py")
v4 = importlib.util.module_from_spec(spec)
sys.stdout = open(os.devnull, "w")
spec.loader.exec_module(v4)
sys.stdout = sys.__stdout__
auc, ap = v4.auc, v4.ap


def prep(tr, trclip, te, teclip):
    for d, c in ((tr, trclip), (te, teclip)):
        for k in ("s95", "s95_raw", "g"):
            d[k] = v4.repair_intra(d[k], d["intra_pic"], c)
    cov = float((tr["s95"] > 0).mean())
    E = {k: v4.ecdf_fit(tr[k]) for k in ("s95", "s95_raw", "r", "g")}
    z = {k: v4.ecdf_apply(E[k], te[k]) for k in E}
    return cov, z


def rows_for(p, z, teclip, cov, w, ws, wr):
    pb = v4.causal_mean(p, teclip, w)
    b = {k: v4.causal_mean(v, teclip, w) for k, v in z.items()}

    def fu(parts):
        num = 0.75 * pb; den = 0.75
        for ww, v in parts:
            num = num + ww * v; den += ww
        return num / den
    return [("Frozen VLM", fu([])),
            ("VLM+raw MV", fu([(ws * cov, b["s95_raw"])])),
            ("VLM+normalised MV", fu([(ws * cov, b["s95"])])),
            ("VLM+coefficient", fu([(wr, b["r"])])),
            ("CoDEF", fu([(ws * cov, b["s95"]), (wr, b["r"])]))]


def load_sh():
    segs = sorted(json.load(open(f"{H}/ds/shtech_official/segments.json")),
                  key=lambda s: s["source_start_global_gt"])
    gt = [int(float(r["label"])) for r in
          csv.DictReader(open(f"{H}/ds/shtech_official/ground_truth.csv"))]
    j = json.load(open(f"{H}/shoff_vlm.json"))["image"]
    vm = dict(zip(j["keys"], j["scores"]))
    order = [("clip%03d" % s["clip_index"], s["count"]) for s in
             sorted(segs, key=lambda s: s["clip_index"])]
    te, teclip = v4.collect(f"{H}/ds/v4/sh_test", order)
    tr, trclip = v4.collect(f"{H}/ds/v4/sh_train")
    keys = []; labs = []
    for ci, s in enumerate(sorted(segs, key=lambda s: s["clip_index"])):
        n = int((teclip == ci).sum())
        for i in range(n):
            keys.append("%d:%d" % (s["clip_index"], i))
            labs.append(gt[s["source_start_global_gt"] + i])
    keep = np.array([i for i, k in enumerate(keys) if k in vm])
    p = np.array([vm[keys[i]] for i in keep])
    lab = np.array([labs[i] for i in keep])
    te = {k: v[keep] for k, v in te.items()}
    return tr, trclip, {k: v for k, v in te.items()}, teclip[keep], p, lab


def report(name, tr, trclip, te, teclip, p, lab, w, ws, wr, nboot=2000):
    cov, z = prep(tr, trclip, te, teclip)
    rows = rows_for(p, z, teclip, cov, w, ws, wr)
    base = rows[0][1]
    rng = np.random.default_rng(0); cl = np.unique(teclip)
    print("\n=== %s: %d train frames, %d test frames, coverage %.3f, "
          "window %d, weights %.2f/%.2f ==="
          % (name, len(trclip), len(lab), cov, w, ws, wr))
    print("  %-20s %8s %8s   %s" % ("row", "AUC", "AP", "paired CI vs VLM"))
    for tag, f in rows:
        d = []
        for _ in range(nboot):
            pick = rng.choice(cl, size=len(cl), replace=True)
            idx = np.concatenate([np.where(teclip == c)[0] for c in pick])
            a1 = auc(lab[idx], f[idx]); a0 = auc(lab[idx], base[idx])
            if np.isfinite(a1) and np.isfinite(a0):
                d.append(a1 - a0)
        ci = "---" if tag == "Frozen VLM" else \
            "[%+.4f, %+.4f]" % tuple(np.percentile(d, [2.5, 97.5]))
        print("  %-20s %8.4f %8.4f   %s" % (tag, auc(lab, f), ap(lab, f), ci))
    return rows


if __name__ == "__main__":
    P = v4.run_ped2()
    tr, trclip, te, teclip, p, lab = P
    cov, z = prep(dict(tr), trclip, dict(te), teclip)
    GRID = list(itertools.product((5, 9, 15, 21), (0.25, 0.5, 0.75),
                                 (0.25, 0.5)))
    cl = np.unique(teclip); held = []
    print("two-fold clip-disjoint selection on Ped2")
    for tag, sel in (("A", cl[0::2]), ("B", cl[1::2])):
        m = np.isin(teclip, sel)
        best = max(GRID, key=lambda g: auc(
            lab[m], rows_for(p, z, teclip, cov, *g)[4][1][m]))
        h = auc(lab[~m], rows_for(p, z, teclip, cov, *best)[4][1][~m])
        print("  half %s -> window %d, w_s %.2f, w_r %.2f, held-out %.4f"
              % (tag, best[0], best[1], best[2], h))
        held.append(best)
    W = int(round(np.mean([h[0] for h in held])))
    WS = float(np.mean([h[1] for h in held]))
    WR = float(np.mean([h[2] for h in held]))
    print("  selected: window %d, w_s %.2f, w_r %.2f" % (W, WS, WR))
    report("Ped2", *P, W, WS, WR)
    if len(glob.glob(f"{H}/ds/v4/sh_train/*.npz")) >= 320:
        report("ShanghaiTech", *load_sh(), W, WS, WR)
    else:
        print("\nShanghaiTech training grids still building (%d/330)"
              % len(glob.glob(f"{H}/ds/v4/sh_train/*.npz")))
