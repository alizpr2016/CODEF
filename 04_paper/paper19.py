"""Final numbers for the letter, CoDEF = row 19: the VLM is called on every I-frame and on any frame whose codec
residual signal (mean of frame-level residual r and region coefficient density e, logit) has moved by more than
tau = 0.5 since the last call; the score is held between calls.  Codec evidence: frame-level + region-level, every frame,
switched gate.  Reference: frozen VLM at 1x on every frame (Qwen).  AUC, AP, paired clip bootstrap 2000 (seed 0), kappa.
Part A: main table.  Part B: ablations (gate, evidence, tau sweep with uniform control)."""
import json, os, numpy as np
src = open("/home/user/vad/paper31.py").read(); exec(src[:src.index("for ds in (")])
TAU = 0.5


def q1_of(z, ds, lab, clip):
    if z["has1"].astype(bool).all(): return z["p1"].astype(float)
    f = "/home/user/vad/output/vlm_scores/fill1x_%s.json" % ds
    if not os.path.exists(f): return None
    res = json.load(open(f)); q1 = np.full(len(lab), np.nan)
    for k in np.unique(clip):
        i = np.where(clip == k)[0]
        for n in range(len(i)):
            x = res.get("%d:%d" % (k, n))
            if x is not None: q1[i[n]] = x
    if np.isnan(q1).any():
        print("   (1x incomplete: %d frames missing)" % int(np.isnan(q1).sum()), flush=True); return None
    return q1


def fuse_g(q, parts, mode):
    num = sum(w * v for w, v in parts); den = sum(w for w, _ in parts)
    k = kappa(q, parts); r = (2 * k - 1) if k >= 0.62 else 0.0
    gA = 1 - np.abs(2 * q - 1)
    g = {"fixed": np.ones_like(q), "uncertainty": gA, "switched": np.maximum(gA, r * (1 - q)),
         "always-on rho": np.maximum(gA, max(0.0, 2 * k - 1) * (1 - q))}[mode]
    return (0.75 * q + g * num) / (0.75 + g * den), k


def cmp(lab, clip, s, b):
    d = boot2(lab, clip, s, b); return "%+.4f [%+.4f,%+.4f]" % (auc(lab, s) - auc(lab, b), d[0], d[1])


PART = os.environ.get("PART", "AB")
for ds in ("ped2", "av", "sh", "ub"):
    z = load(ds); lab, clip, cov, it, eb = z["lab"], z["clip"], float(z["cov"]), z["it"], z["eb"]
    fr = [(0.62 * cov, z["s95"]), (0.5, z["r"])]; reg = [(0.62 * cov, z["mb"]), (0.5, eb)]; both = fr + reg
    sig = (z["r"] + eb) / 2
    call = sched_old(clip, it, sig, TAU); frac = call.mean()
    first = np.zeros(len(clip), bool)
    for k in np.unique(clip): first[np.where(clip == k)[0][0]] = True
    cI = it | first; cU = sched_uniform(clip, frac)
    q1 = q1_of(z, ds, lab, clip); v1 = cm(q1, clip) if q1 is not None else None
    vl = [("Qwen 2x", z["p"])]
    g = "/home/user/vad/cdf/gem_%s.npz" % ds
    if os.path.exists(g):
        G = np.load(g); assert len(G["p"]) == len(lab) and (G["lab"] == lab).all(); vl.append(("Gemma 2x", G["p"]))
    print("== %s  frames %d  clips %d  VLM calls %.2f%%  (I-frames %.2f%%, triggered %.2f%%)" % (
        NM[ds], len(lab), len(np.unique(clip)), 100 * frac, 100 * cI.mean(), 100 * (call & ~cI).mean()), flush=True)
    if v1 is not None: print("   Qwen 1x every frame (reference) AUC %.4f  AP %.4f" % (auc(lab, v1), AP(lab, v1)), flush=True)
    for vn, p in vl:
        full = cm(p, clip); hp = hold_calls(p, clip, call); main, kmain = fuse_g(hp, both, "switched")
        print("  -- %s" % vn, flush=True)
        if "A" in PART:
            rows = [("VLM 2x, every frame", full, None),
                    ("VLM, I-frames + triggered, held", hp, None),
                    ("VLM, I-frames + triggered, held, 7-frame mean", cm(hp, clip), None),
                    ("VLM held + frame-level evidence", fuse_g(hp, fr, "switched")[0], hp),
                    ("CoDEF (I-frames + triggered, frame + region)", main, hp),
                    ("Uniform calls, same budget, same fusion", fuse_g(hold_calls(p, clip, cU), both, "switched")[0], hold_calls(p, clip, cU)),
                    ("I-frames only, same fusion", fuse_g(hold_calls(p, clip, cI), both, "switched")[0], hold_calls(p, clip, cI)),
                    ("VLM every frame + same fusion", fuse_g(full, both, "switched")[0], full)]
            for name, s, q in rows:
                t = "   %-48s AUC %.4f  AP %.4f" % (name, auc(lab, s), AP(lab, s))
                if q is not None: t += "  kappa %.3f" % kappa(q, both if "frame-level" not in name else fr)
                if name != "VLM 2x, every frame": t += "  vs VLM2x %s" % cmp(lab, clip, s, full)
                if vn == "Qwen 2x" and v1 is not None: t += "  vs VLM1x %s" % cmp(lab, clip, s, v1)
                if name.startswith(("Uniform", "I-frames only", "VLM every frame +", "VLM, I-frames + triggered, held, 7")):
                    t += "  CoDEF minus this %s" % cmp(lab, clip, main, s)
                print(t, flush=True)
        if "B" in PART:
            for mode in ("fixed", "uncertainty", "always-on rho", "switched"):
                s, k = fuse_g(hp, both, mode)
                print("   gate %-14s AUC %.4f  kappa %.3f  vs VLM2x %s" % (mode, auc(lab, s), k, cmp(lab, clip, s, full)), flush=True)
            for nm, parts in (("frame-level only", fr), ("region-level only", reg), ("motion only", [fr[0], reg[0]]),
                              ("coefficients only", [fr[1], reg[1]]), ("frame + region", both)):
                s, k = fuse_g(hp, parts, "switched")
                print("   evidence %-18s AUC %.4f  kappa %.3f  vs VLM2x %s" % (nm, auc(lab, s), k, cmp(lab, clip, s, full)), flush=True)
            for tau in (99, 2.0, 1.0, 0.75, 0.5, 0.25):
                c = sched_old(clip, it, sig, tau); f = c.mean(); h = hold_calls(p, clip, c)
                s = fuse_g(h, both, "switched")[0]; hu = hold_calls(p, clip, sched_uniform(clip, f)); u = fuse_g(hu, both, "switched")[0]
                print("   tau %4s calls %5.2f%%  VLM held %.4f  CoDEF %.4f  vs VLM2x %s  uniform %.4f  trig-unif %s" % (
                    "I" if tau == 99 else "%.2f" % tau, 100 * f, auc(lab, h), auc(lab, s), cmp(lab, clip, s, full),
                    auc(lab, u), cmp(lab, clip, s, u)), flush=True)
print("PAPER19 DONE", flush=True)
