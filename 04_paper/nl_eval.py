"""Non-linear fusion for the main setup (VLM on I-frames at 2x + frame-level + region-level codec evidence),
compared with the linear switched-gate fusion (row 12) and with the standard VLM at 1x on every frame.
Pre-specified candidates (no tuning on test labels):
  N1  codec-corrected hold: logit S_t = logit p_I + (logit c_t - logit c_I), c = frame+region codec evidence
      (paper weights), p_I/c_I = values at the last I-frame.  Label-free, no parameters.
  N3  small MLP (16 tanh units, numpy, full-batch Adam 400 steps), leave-one-dataset-out (trained on the other three datasets' frames).
All outputs get the paper's causal mean (7 frames).  Clip bootstrap 1000, seed 0."""
import sys, numpy as np
DS = ["ped2", "av", "sh", "ub"]; NM = {"ped2": "Ped2", "av": "Avenue", "sh": "ShanghaiTech", "ub": "UBnormal"}
E = 1e-4


def auc(y, s):
    y = np.asarray(y, int); o = np.argsort(s, kind="mergesort"); ss = s[o]; r = np.empty(len(s)); i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]: j += 1
        r[o[i:j + 1]] = 0.5 * (i + j) + 1; i = j + 1
    P = y.sum(); N = len(y) - P
    return (r[y == 1].sum() - P * (P + 1) / 2) / (P * N)


def boot(y, clip, s, b, n=1000):
    rng = np.random.default_rng(0); cl = np.unique(clip); ix = {k: np.where(clip == k)[0] for k in cl}; d = []
    for _ in range(n):
        i = np.concatenate([ix[k] for k in rng.choice(cl, len(cl))])
        if y[i].min() == y[i].max(): continue
        d.append(auc(y[i], s[i]) - auc(y[i], b[i]))
    return np.percentile(d, [2.5, 97.5])


def cm(x, clip, w=7):
    o = np.empty_like(x, dtype=float)
    for c in np.unique(clip):
        i = np.where(clip == c)[0]; cs = np.cumsum(np.r_[0, x[i]])
        k = np.arange(1, len(i) + 1); lo = np.maximum(0, k - w); o[i] = (cs[k] - cs[lo]) / (k - lo)
    return o


def held(q, clip, it):
    o = np.empty_like(q, dtype=float); age = np.zeros(len(q))
    for c in np.unique(clip):
        i = np.where(clip == c)[0]; last = q[i[0]]; a = 0
        for j in i:
            if it[j]: last = q[j]; a = 0
            o[j] = last; age[j] = a; a += 1
    return o, age


def gate_fuse(q, parts):
    num = sum(w * v for w, v in parts); den = sum(w for w, _ in parts); c = num / den
    hi, lo = q > .9, q < .1
    k = auc(np.r_[np.ones(hi.sum()), np.zeros(lo.sum())], np.r_[c[hi], c[lo]]) if min(hi.sum(), lo.sum()) >= 20 else 0.5
    r = max(0.0, 2 * k - 1) if k >= 0.62 else 0.0
    g = np.maximum(1 - np.abs(2 * q - 1), r * (1 - q))
    return (0.75 * q + g * num) / (0.75 + g * den)


def lg(x): x = np.clip(x, E, 1 - E); return np.log(x / (1 - x))


D = {}
for ds in DS:
    z = dict(np.load("/home/user/vad/cdf/nl_%s.npz" % ds)); cov = float(z["cov"])
    clip, it = z["clip"], z["intra"].astype(bool)
    parts = [(0.62 * cov, z["s95"]), (0.5, z["r"]), (0.62 * cov, z["mb"]), (0.5, z["eb"])]
    c = sum(w * v for w, v in parts) / sum(w for w, _ in parts)
    pI, age = held(z["p"], clip, it); cI, _ = held(c, clip, it)
    zc = lg(c); zI = lg(cI)
    z.update(parts=parts, c=c, pI=pI, age=age, zc=zc, zI=zI)
    z["X"] = np.c_[lg(pI), age / 32.0, (0.62 * cov * z["s95"] + 0.5 * z["r"]) / (0.62 * cov + 0.5), z["mb"], z["eb"], zc - zI, lg(cm(z["p"], clip))]
    D[ds] = z
# N3 needs the full-VLM feature removed (last column uses every frame) -> drop it: keep columns 0..5
def mlp_fit(X, y, H=16, steps=400, lr=0.01, seed=0):
    rng = np.random.default_rng(seed); mu, sd = X.mean(0), X.std(0) + 1e-6; X = (X - mu) / sd
    P = [rng.normal(0, 1 / np.sqrt(X.shape[1]), (X.shape[1], H)), np.zeros(H), rng.normal(0, 1 / np.sqrt(H), H), np.zeros(1)]
    M = [np.zeros_like(p) for p in P]; V = [np.zeros_like(p) for p in P]
    for t in range(1, steps + 1):
        h = np.tanh(X @ P[0] + P[1]); o = 1 / (1 + np.exp(-(h @ P[2] + P[3]))); g = (o - y) / len(y)
        gh = np.outer(g, P[2]) * (1 - h ** 2)
        G = [X.T @ gh + 1e-4 * P[0], gh.sum(0), h.T @ g + 1e-4 * P[2], np.array([g.sum()])]
        for k in range(4):
            M[k] = 0.9 * M[k] + 0.1 * G[k]; V[k] = 0.999 * V[k] + 0.001 * G[k] ** 2
            P[k] -= lr * (M[k] / (1 - 0.9 ** t)) / (np.sqrt(V[k] / (1 - 0.999 ** t)) + 1e-8)
    return lambda Z: 1 / (1 + np.exp(-(np.tanh(((Z - mu) / sd) @ P[0] + P[1]) @ P[2] + P[3])))
for ds in DS:
    tr = [d for d in DS if d != ds]; rng = np.random.default_rng(0); Xs, ys = [], []
    for d in tr:
        n = len(D[d]["lab"]); i = rng.choice(n, min(n, 30000), replace=False)
        Xs.append(D[d]["X"][i, :6]); ys.append(D[d]["lab"][i])
    f = mlp_fit(np.concatenate(Xs), np.concatenate(ys).astype(float)); D[ds]["n3"] = f(D[ds]["X"][:, :6])
for ds in DS:
    z = D[ds]; lab, clip = z["lab"], z["clip"]
    v2 = cm(z["p"], clip); lin = gate_fuse(z["pI"], z["parts"])
    n1 = cm(1 / (1 + np.exp(-(lg(z["pI"]) + z["zc"] - z["zI"]))), clip)
    n3 = cm(z["n3"], clip)
    print("== %s  frames %d" % (NM[ds], len(lab)), flush=True)
    print("   full set:  VLM 2x every frame %.4f | row 12 linear %.4f | N1 codec-corrected hold %.4f | N3 MLP (LODO) %.4f" % (
        auc(lab, v2), auc(lab, lin), auc(lab, n1), auc(lab, n3)), flush=True)
    for nm, s in (("N1", n1), ("N3", n3)):
        lo, hi = boot(lab, clip, s, lin); print("     %s vs row 12 linear: %+.4f [%+.4f, %+.4f]" % (nm, auc(lab, s) - auc(lab, lin), lo, hi), flush=True)
    h = z["has1"].astype(bool)
    if h.sum() and lab[h].min() != lab[h].max():
        cl = np.unique(clip[h]); m = np.isin(clip, cl) & h
        v1 = cm(z["p1"], clip)
        tag = "full set" if m.all() else "1x sample (%d clips, %d frames)" % (len(cl), m.sum())
        print("   vs standard VLM 1x every frame, on %s: VLM 1x %.4f" % (tag, auc(lab[m], v1[m])), flush=True)
        for nm, s in (("VLM 2x", v2), ("row 12 linear", lin), ("N1", n1), ("N3", n3)):
            lo, hi = boot(lab[m], clip[m], s[m], v1[m])
            print("     %-14s %.4f  vs 1x %+.4f [%+.4f, %+.4f]" % (nm, auc(lab[m], s[m]), auc(lab[m], s[m]) - auc(lab[m], v1[m]), lo, hi), flush=True)
print("NL DONE")
