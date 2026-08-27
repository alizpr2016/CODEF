#!/usr/bin/env python3
"""Paired Delta-AUC confidence intervals for the CoDEF letter.

The clip is the sampling unit: frames inside a clip are not independent, so the
bootstrap resamples whole clips with replacement and both configurations are
scored on the *same* resample. That pairing is what makes the interval on the
difference much tighter than the interval on either absolute AUC, and it is the
quantity the reviewer asked for.

Run on the VPS:
    python3 ci_deltas.py            # 10,000 replicates (default)
    python3 ci_deltas.py 1000       # faster, for a quick check
"""
import importlib.util, glob, os, sys
import numpy as np

H = os.path.expanduser("~")
W, WS, WR = 7, 0.62, 0.50          # the constants the letter reports
NBOOT = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
SEED = 0


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.stdout = open(os.devnull, "w")
    spec.loader.exec_module(m)
    sys.stdout = sys.__stdout__
    return m


v4 = _load("v4", f"{H}/v4eval.py")
vf = _load("vf", f"{H}/v4final.py")
auc = v4.auc


def flow_cues(d, order=None):
    files = {os.path.basename(f)[:-4]: f for f in glob.glob(f"{d}/*.npz")}
    keys = order if order is not None else [(t, None) for t in sorted(files)]
    cols = {}
    for tag, n in keys:
        if tag not in files:
            continue
        z = np.load(files[tag])
        T = len(z["s95"]) if n is None else min(n, len(z["s95"]))
        for k in ("s95", "res"):
            cols.setdefault(k, []).append(np.asarray(z[k])[:T])
    return {k: np.concatenate(v) for k, v in cols.items()} if cols else None


def build(name, loader, flowdir, order):
    tr, trclip, te, teclip, p, lab = loader()
    for d, c in ((tr, trclip), (te, teclip)):
        d["s95"] = v4.repair_intra(d["s95"], d["intra_pic"], c)
    cov = float((tr["s95"] > 0).mean())
    pb = v4.causal_mean(p, teclip, W)
    sb = v4.causal_mean(v4.ecdf_apply(v4.ecdf_fit(tr["s95"]), te["s95"]), teclip, W)
    rb = v4.causal_mean(v4.ecdf_apply(v4.ecdf_fit(tr["r"]), te["r"]), teclip, W)
    cfg = {
        "semantic baseline": pb,
        "VLM+normalised MV": (0.75 * pb + WS * cov * sb) / (0.75 + WS * cov),
        "VLM+coefficient": (0.75 * pb + WR * rb) / (0.75 + WR),
        "CoDEF": (0.75 * pb + WS * cov * sb + WR * rb) / (0.75 + WS * cov + WR),
    }
    ftr = flow_cues(flowdir.replace("_test", "_train"))
    fte = flow_cues(flowdir, order)
    if ftr and fte:
        n = min(len(fte["s95"]), len(lab))
        fs = v4.causal_mean(v4.ecdf_apply(v4.ecdf_fit(ftr["s95"]), fte["s95"][:n]),
                            teclip[:n], W)
        fr = v4.causal_mean(v4.ecdf_apply(v4.ecdf_fit(ftr["res"]), fte["res"][:n]),
                            teclip[:n], W)
        if n == len(lab):
            cfg["VLM+Farneback flow"] = (0.75 * pb + WS * fs + WR * fr) / (0.75 + WS + WR)
    return name, lab, teclip, cfg


def paired_ci(lab, clip, a, b, nboot=NBOOT, seed=SEED):
    """Delta = AUC(a) - AUC(b), 95% percentile interval, clips resampled jointly."""
    rng = np.random.default_rng(seed)
    cl = np.unique(clip)
    idx_by_clip = {c: np.where(clip == c)[0] for c in cl}
    d = []
    for _ in range(nboot):
        pick = rng.choice(cl, size=len(cl), replace=True)
        idx = np.concatenate([idx_by_clip[c] for c in pick])
        x, y = auc(lab[idx], a[idx]), auc(lab[idx], b[idx])
        if np.isfinite(x) and np.isfinite(y):
            d.append(x - y)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return auc(lab, a) - auc(lab, b), lo, hi


segs_p2 = None
try:
    import json
    segs_p2 = sorted(json.load(open(f"{H}/qpsweep/qp27/segments.json")),
                     key=lambda s: s["clip_index"])
    order_p2 = [("clip%03d" % s["clip_index"], s["count"]) for s in segs_p2]
    shs = sorted(json.load(open(f"{H}/ds/shtech_official/segments.json")),
                 key=lambda s: s["clip_index"])
    order_sh = [("clip%03d" % s["clip_index"], s["count"]) for s in shs]
except Exception as e:
    print("segment files missing:", e); raise SystemExit(1)

print("cluster bootstrap, %d replicates, percentile interval, seed %d, "
      "resampling unit = clip\n" % (NBOOT, SEED))
for name, loader, fdir, order in (
        ("Ped2", v4.run_ped2, f"{H}/ds/v4flow/ped2_test", order_p2),
        ("ShanghaiTech", vf.load_sh, f"{H}/ds/v4flow/sh_test", order_sh)):
    nm, lab, clip, cfg = build(name, loader, fdir, order)
    print("=== %s (%d clips, %d frames) ===" % (nm, len(np.unique(clip)), len(lab)))
    for row in ("semantic baseline", "VLM+normalised MV", "VLM+coefficient",
                "CoDEF", "VLM+Farneback flow"):
        if row in cfg:
            print("   %-20s AUC %.4f" % (row, auc(lab, cfg[row])))
    print("   -- paired contrasts --")
    for other in ("semantic baseline", "VLM+normalised MV", "VLM+coefficient",
                  "VLM+Farneback flow"):
        if other not in cfg:
            continue
        d, lo, hi = paired_ci(lab, clip, cfg["CoDEF"], cfg[other])
        mark = "" if lo > 0 or hi < 0 else "   (spans zero: not resolved)"
        print("   CoDEF - %-20s %+0.4f  [%+0.4f, %+0.4f]%s"
              % (other, d, lo, hi, mark))
    print()
