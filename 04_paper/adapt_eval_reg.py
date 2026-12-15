"""Adaptive VLM calls driven by the bitstream: the VLM is called on every I-frame and, in addition, on any frame
where the trigger signal -- residual evidence (mean of frame-level residual r and region-level coefficient
density e; main) or all codec evidence (frame + region, paper weights; secondary) -- has moved by more than tau in logit since the last VLM
call.  Simulated from the existing every-frame VLM scores (2x; 1x where available).  For each tau the same call
budget is also spent uniformly (period chosen to match the number of calls) as the control.  Fusion = region-level only
(switched gate, m + e) on the held score of the last call.  Clip bootstrap 1000, seed 0."""
import numpy as np
exec(open("/home/user/vad/nl_eval.py").read().split("D = {}")[0])
DS = ["ped2", "av", "sh", "ub"]


def sched_adapt(clip, it, c, tau, reset=True):
    """VLM on every I-frame; base = residual of the first frame after the I-frame; any later frame whose
    residual differs from the base by more than tau (logit) is also sent to the VLM.  reset=True: the base
    then moves to that frame; reset=False: the base stays until the next I-frame."""
    call = np.zeros(len(c), bool); lc = lg(c)
    for k in np.unique(clip):
        i = np.where(clip == k)[0]; base = None; pend = True
        for n, j in enumerate(i):
            if it[j] or n == 0: call[j] = True; pend = True; continue
            if pend: base = lc[j]; pend = False; continue
            if abs(lc[j] - base) > tau:
                call[j] = True
                if reset: base = lc[j]
    return call


def sched_uniform(clip, frac):
    call = np.zeros(len(clip), bool)
    for k in np.unique(clip):
        i = np.where(clip == k)[0]; n = max(1, int(round(len(i) * frac)))
        call[i[np.unique(np.linspace(0, len(i) - 1, n).round().astype(int))]] = True
    return call


def hold_calls(q, clip, call):
    o = np.empty(len(q))
    for k in np.unique(clip):
        i = np.where(clip == k)[0]; last = q[i[0]]
        for j in i:
            if call[j]: last = q[j]
            o[j] = last
    return o


for ds in DS:
    z = dict(np.load("/home/user/vad/cdf/nl_%s.npz" % ds)); cov = float(z["cov"]); lab, clip = z["lab"], z["clip"]
    it = z["intra"].astype(bool)
    parts = [(0.62 * cov, z["mb"]), (0.5, z["eb"])]   # region-level only
    c = sum(w * v for w, v in parts) / sum(w for w, _ in parts)
    v2 = cm(z["p"], clip)
    h = z["has1"].astype(bool); full1 = h.all()
    v1 = cm(z["p1"], clip) if full1 else None
    print("== %s  frames %d  VLM 2x every frame %.4f%s" % (NM[ds], len(lab), auc(lab, v2),
          ("  VLM 1x every frame %.4f" % auc(lab, v1)) if full1 else "  (1x only on a sample)"), flush=True)
    print("   tau   calls%%   adaptive 2x   uniform 2x (same calls)   adaptive-uniform [CI]      adaptive vs VLM 2x [CI]%s" % (
        "      adaptive 1x   vs VLM 1x [CI]" if full1 else ""), flush=True)
    for trig, sig, rs in (("region residual e, base reset at each call", z["eb"], True), ("region residual e, base fixed until next I-frame", z["eb"], False), ("region m+e, base reset", c, True)):
     print("   trigger = %s" % trig, flush=True)
     for tau in ((99, 3.0, 2.0, 1.5, 1.0, 0.75, 0.5) if trig.startswith("region residual e") else (2.0, 1.0, 0.5)):
        call = sched_adapt(clip, it, sig, tau, rs); frac = call.mean()
        a = gate_fuse(hold_calls(z["p"], clip, call), parts)
        u = gate_fuse(hold_calls(z["p"], clip, sched_uniform(clip, frac)), parts)
        d1 = boot(lab, clip, a, u); d2 = boot(lab, clip, a, v2)
        t = "   %4s  %5.1f%%   %.4f        %.4f                  %+.4f [%+.4f,%+.4f]   %+.4f [%+.4f,%+.4f]" % (
            "I" if tau == 99 else "%.2f" % tau, 100 * frac, auc(lab, a), auc(lab, u), auc(lab, a) - auc(lab, u), d1[0], d1[1],
            auc(lab, a) - auc(lab, v2), d2[0], d2[1])
        if full1:
            a1 = gate_fuse(hold_calls(z["p1"], clip, call), parts); d3 = boot(lab, clip, a1, v1)
            t += "   %.4f   %+.4f [%+.4f,%+.4f]" % (auc(lab, a1), auc(lab, a1) - auc(lab, v1), d3[0], d3[1])
        print(t, flush=True)
print("ADAPT REGION DONE")
