#!/usr/bin/env python3
"""The v4 protocol, end to end: calibration fitted on the official normal
training split, causal trailing filtering at test time, and the matched
sequence of interventions that Table I reports.

Nothing here uses a test-time rank. Each codec statistic is mapped through an
empirical CDF fitted only on training video, with mid-ranks for ties so that the
large mass at s95 = 0 does not collapse; the semantic score is already a
probability and is used directly. The trailing average never crosses a clip
boundary and never looks ahead.
"""
import csv, glob, json, os, sys
import numpy as np

H = os.path.expanduser("~")
WIN = 15


def auc(lab, sc):
    lab = np.asarray(lab, int); sc = np.asarray(sc, float)
    npos, nneg = int((lab == 1).sum()), int((lab == 0).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    o = np.argsort(sc, kind="mergesort"); r = np.empty(len(sc)); ss = sc[o]; i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        r[o[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return (r[lab == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


def ap(lab, sc):
    lab = np.asarray(lab, int)
    o = np.argsort(-np.asarray(sc, float), kind="mergesort")
    l = lab[o]; tp = np.cumsum(l)
    return float(((tp / np.arange(1, len(l) + 1)) * l).sum() / max(l.sum(), 1))


def ecdf_fit(z):
    """Mid-rank empirical CDF of the training values, stored as sorted values
    with their mid-rank probabilities."""
    z = np.sort(np.asarray(z, float))
    return z


def ecdf_apply(zs, x):
    x = np.asarray(x, float)
    lo = np.searchsorted(zs, x, side="left")
    hi = np.searchsorted(zs, x, side="right")
    return (lo + 0.5 * (hi - lo)) / max(len(zs), 1)


def causal_mean(x, clip, w=WIN):
    """Trailing average over the last min(w, t+1) frames; resets at clip start."""
    x = np.asarray(x, float); out = np.empty_like(x)
    for k in np.unique(clip):
        i = np.where(clip == k)[0]
        v = x[i]
        cs = np.concatenate(([0.0], np.cumsum(v)))
        n = np.minimum(np.arange(len(v)) + 1, w)
        lo = np.arange(len(v)) + 1 - n
        out[i] = (cs[np.arange(len(v)) + 1] - cs[lo]) / n
    return out


def frame_stats(path):
    d = np.load(path)
    mv = np.asarray(d["mv"], np.float32)          # reference-distance normalised
    mvr = np.asarray(d["mv_raw"], np.float32)
    re_ = np.asarray(d["re"], np.float32)
    dp = np.asarray(d["depth"], np.float32)
    it = np.asarray(d["intra"], np.uint8)
    T = mv.shape[0]
    f2 = mv.reshape(T, -1); r2 = re_.reshape(T, -1)
    out = {
        "s95": np.percentile(f2, 95, axis=1),
        "s95_raw": np.percentile(mvr.reshape(T, -1), 95, axis=1),
        "r": r2.sum(axis=1) / f2.shape[1],
        "g": (dp.reshape(T, -1) * f2).sum(axis=1),
        "stype": np.asarray(d["stype"], np.uint8),
        "sqp": np.asarray(d["sqp"], np.uint8),
    }
    out["intra_pic"] = (it.reshape(T, -1).mean(axis=1) > 0.95).astype(np.uint8)
    return out


def collect(gdir, order=None):
    """order: list of (tag, n_frames) to keep alignment with the label track."""
    files = {os.path.basename(f)[:-4]: f for f in glob.glob(f"{gdir}/*.npz")}
    keys = order if order is not None else [(t, None) for t in sorted(files)]
    cols = {}; clip = []
    for ci, (tag, n) in enumerate(keys):
        if tag not in files:
            continue
        st = frame_stats(files[tag])
        T = len(st["s95"]) if n is None else min(n, len(st["s95"]))
        for k, v in st.items():
            cols.setdefault(k, []).append(np.asarray(v)[:T])
        clip.append(np.full(T, ci))
    return ({k: np.concatenate(v) for k, v in cols.items()},
            np.concatenate(clip))


def repair_intra(x, ip, clip):
    """All-intra pictures carry no motion; carry the previous inter value."""
    x = np.asarray(x, float).copy()
    for k in np.unique(clip):
        i = np.where(clip == k)[0]
        v = x[i]; m = ip[i].astype(bool)
        for a in np.where(m)[0]:
            b = a - 1
            while b >= 0 and m[b]:
                b -= 1
            if b >= 0:
                v[a] = v[b]
        x[i] = v
    return x


def run_ped2():
    tr, trclip = collect(f"{H}/ds/v4/ped2_train")
    segs = sorted(json.load(open(f"{H}/qpsweep/qp27/segments.json")),
                  key=lambda s: s["clip_index"])
    order = [("clip%03d" % s["clip_index"], s["count"]) for s in segs]
    te, teclip = collect(f"{H}/ds/v4/ped2_test", order)
    r = json.load(open(f"{H}/rep_sel_1.json"))["image"]
    vm = dict(zip(r["keys"], r["scores"])); lm = dict(zip(r["keys"], r["labels"]))
    keys = []
    for ci, s in enumerate(segs):
        n = (teclip == ci).sum()
        keys += ["%d:%d" % (s["clip_index"], i) for i in range(n)]
    keep = np.array([i for i, k in enumerate(keys) if k in vm])
    p = np.array([vm[keys[i]] for i in keep])
    lab = np.array([lm[keys[i]] for i in keep])
    te = {k: v[keep] for k, v in te.items()}; teclip = teclip[keep]
    return tr, trclip, te, teclip, p, lab


def evaluate(name, tr, trclip, te, teclip, p, lab):
    for d, c in ((tr, trclip), (te, teclip)):
        for k in ("s95", "s95_raw", "g"):
            d[k] = repair_intra(d[k], d["intra_pic"], c)
    cov = float((tr["s95"] > 0).mean())
    E = {k: ecdf_fit(tr[k]) for k in ("s95", "s95_raw", "r", "g")}
    z = {k: ecdf_apply(E[k], te[k]) for k in E}
    bar = {k: causal_mean(v, teclip) for k, v in z.items()}
    pb = causal_mean(p, teclip)

    def fuse(parts):
        num = 0.75 * pb; den = 0.75
        for w, v in parts:
            num = num + w * v; den += w
        return num / den

    rows = [
        ("Frozen VLM", fuse([])),
        ("VLM+raw MV", fuse([(0.5 * cov, bar["s95_raw"])])),
        ("VLM+normalised MV", fuse([(0.5 * cov, bar["s95"])])),
        ("VLM+coefficient", fuse([(0.25, bar["r"])])),
        ("CoDEF", fuse([(0.5 * cov, bar["s95"]), (0.25, bar["r"])])),
        ("CoDEF+granularity", fuse([(0.5 * cov, bar["s95"]), (0.25, bar["r"]),
                                    (0.5 * cov, bar["g"])])),
    ]
    base = rows[0][1]
    rng = np.random.default_rng(0); cl = np.unique(teclip)
    print("\n=== %s: %d train frames, %d test frames, coverage %.3f ==="
          % (name, len(trclip), len(lab), cov))
    print("  %-22s %8s %8s   %-22s" % ("row", "AUC", "AP", "paired CI vs VLM"))
    for tag, f in rows:
        d = []
        for _ in range(2000):
            pick = rng.choice(cl, size=len(cl), replace=True)
            idx = np.concatenate([np.where(teclip == c)[0] for c in pick])
            a = auc(lab[idx], f[idx]); b = auc(lab[idx], base[idx])
            if np.isfinite(a) and np.isfinite(b):
                d.append(a - b)
        lo, hi = np.percentile(d, [2.5, 97.5]) if d else (float("nan"),) * 2
        ci = "---" if tag == "Frozen VLM" else "[%+.4f, %+.4f]" % (lo, hi)
        print("  %-22s %8.4f %8.4f   %-22s"
              % (tag, auc(lab, f), ap(lab, f), ci))
    return rows, lab, teclip


if __name__ == "__main__":
    evaluate("Ped2", *run_ped2())
