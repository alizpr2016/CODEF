"""Why adaptive VLM triggering does not beat uniform sampling, and a hybrid scheduler.
Part A (diagnostics, region-only main setup, trigger = region residual e):
  A1 position of extra calls inside the GOP (fixed base vs base reset)
  A2 delay from a label change (onset/offset) to the next VLM call, adaptive vs uniform, same calls
  A3 wasted calls (VLM score barely changed vs the held score) and staleness |p - held|
  A4 does the residual change at anomaly onsets?  AUC of |e_t - e_{t-8}| (logit) for onset windows vs the rest
  A5 (ShanghaiTech) calls per scene vs scene AUC of the residual
Part B (hybrid): I-frames + forced call when no call for G frames + residual trigger tau (base reset at every call).
  Compared with uniform at the same calls and with the full VLM.  Clip bootstrap 1000, seed 0."""
import numpy as np
exec(open("/home/user/vad/nl_eval.py").read().split("D = {}")[0])
exec("\n".join(l for l in open("/home/user/vad/adapt_eval_reg.py").read().split("for ds in DS:")[0].splitlines() if not l.startswith("exec(")))
DS = ["ped2", "av", "sh", "ub"]


def sched_hybrid(clip, it, c, tau, G):
    call = np.zeros(len(c), bool); lc = lg(c)
    for k in np.unique(clip):
        i = np.where(clip == k)[0]; base = None; pend = True; last = 0
        for n, j in enumerate(i):
            if it[j] or n == 0: call[j] = True; pend = True; last = n; continue
            if pend: base = lc[j]; pend = False
            if n - last >= G or abs(lc[j] - base) > tau:
                call[j] = True; base = lc[j]; last = n
    return call


def changes(lab, clip):
    ch = []
    for k in np.unique(clip):
        i = np.where(clip == k)[0]; l = lab[i]
        ch += [i[m] for m in np.where(l[1:] != l[:-1])[0] + 1]
    return np.array(ch, int)


def delay(call, clip, ch):
    d = []
    for j in ch:
        k = clip[j]; e = j
        while e < len(call) and clip[e] == k and not call[e]: e += 1
        d.append(e - j)
    d = np.array(d); return d.mean(), np.percentile(d, 90)


def hold_raw(p, clip, call):
    o = np.empty(len(p)); prev = np.empty(len(p))
    for k in np.unique(clip):
        i = np.where(clip == k)[0]; last = p[i[0]]
        for j in i:
            prev[j] = last
            if call[j]: last = p[j]
            o[j] = last
    return o, prev


def gop_pos(it, clip):
    pos = np.zeros(len(it), int)
    for k in np.unique(clip):
        i = np.where(clip == k)[0]; q = 0
        for n, j in enumerate(i):
            q = 0 if (it[j] or n == 0) else q + 1; pos[j] = q
    return pos


for ds in DS:
    z = dict(np.load("/home/user/vad/cdf/nl_%s.npz" % ds)); cov = float(z["cov"]); lab, clip = z["lab"], z["clip"]
    it = z["intra"].astype(bool); e = z["eb"]; p = z["p"]
    parts = [(0.62 * cov, z["mb"]), (0.5, e)]
    v2 = cm(p, clip); full1 = z["has1"].astype(bool).all(); v1 = cm(z["p1"], clip) if full1 else None
    ch = changes(lab, clip); near = np.zeros(len(lab), bool)
    for j in ch: near[max(0, j - 16):j + 16] = True
    print("== %s  frames %d  label changes %d  VLM 2x %.4f" % (NM[ds], len(lab), len(ch), auc(lab, v2)), flush=True)
    pos = gop_pos(it, clip)
    print("  A1/A2/A3  schedule                     calls%  extra-call GOP position (0-7/8-15/16-23/24-31)  delay to call at label change mean/p90   wasted calls  staleness all/near")
    rows = []
    for name, call in [("I-frames only", sched_adapt(clip, it, e, 99)), ("adaptive reset tau=1.0", sched_adapt(clip, it, e, 1.0, True)),
                       ("adaptive fixed tau=2.0", sched_adapt(clip, it, e, 2.0, False)), ("adaptive fixed tau=1.0", sched_adapt(clip, it, e, 1.0, False))]:
        rows.append((name, call)); rows.append(("  uniform, same calls", sched_uniform(clip, call.mean())))
    for name, call in rows:
        ex = call & ~it & (pos > 0)
        h = np.histogram(pos[ex], bins=[0, 8, 16, 24, 32])[0]; h = h / max(1, h.sum())
        dm, d90 = delay(call, clip, ch)
        hr, prev = hold_raw(p, clip, call); nc = call & ~it
        w = np.mean(np.abs(p[nc] - prev[nc]) < 0.05) if nc.any() else float("nan")
        st = np.abs(p - hr)
        print("  %-36s %5.1f%%  %s   %5.1f / %5.1f   %5.2f   %.4f / %.4f" % (name, 100 * call.mean(),
              " ".join("%.2f" % x for x in h) if ex.any() else "   -   ", dm, d90, w, st.mean(), st[near].mean()), flush=True)
    # A4: residual change at onsets
    le = lg(e); dl = np.zeros(len(e))
    for k in np.unique(clip):
        i = np.where(clip == k)[0]
        dl[i[8:]] = np.abs(le[i[8:]] - le[i[:-8]])
    on = []
    for k in np.unique(clip):
        i = np.where(clip == k)[0]; l = lab[i]
        on += [i[m] for m in np.where((l[1:] == 1) & (l[:-1] == 0))[0] + 1]
    win = np.zeros(len(e), bool)
    for j in on: win[j:j + 8] = True
    rest = ~win & ~near
    if win.any() and rest.any():
        print("  A4  |delta residual over 8 frames| at onsets: AUC onset-window vs rest %.3f   median onset %.3f  rest %.3f  (onsets %d)" % (
              auc(np.r_[np.ones(win.sum()), np.zeros(rest.sum())], np.r_[dl[win], dl[rest]]), np.median(dl[win]), np.median(dl[rest]), len(on)), flush=True)
    dp = np.zeros(len(p))
    for k in np.unique(clip):
        i = np.where(clip == k)[0]; dp[i[8:]] = np.abs(p[i[8:]] - p[i[:-8]])
    big = dp > 0.3
    print("  A4b frames where the VLM score moved >0.3 in 8 frames: %.1f%%; residual trigger fires (|d|>1.0) on %.1f%% of them vs %.1f%% elsewhere" % (
          100 * big.mean(), 100 * np.mean(dl[big] > 1.0) if big.any() else float("nan"), 100 * np.mean(dl[~big] > 1.0)), flush=True)
    if ds == "sh":
        call = sched_adapt(clip, it, e, 1.0, True)
        cl = np.array([str(x) for x in clip]); sc = np.array([x.split("_")[0] if "_" in x else "?" for x in cl])
        if (sc != "?").all():
            print("  A5  scene  frames%  calls/frame  residual AUC (scene)")
            for s in sorted(set(sc)):
                m = sc == s
                ra = auc(lab[m], e[m]) if 0 < lab[m].mean() < 1 else float("nan")
                print("      %s   %5.1f%%   %.3f   %.3f" % (s, 100 * m.mean(), call[m].mean(), ra), flush=True)
        else:
            print("  A5  clip ids are not scene-coded (%s); skipped" % cl[:2], flush=True)
    # Part B: hybrid
    print("  B  hybrid: I-frames + forced call after G frames without a call + residual trigger (base reset)")
    print("     G   tau    calls%%   hybrid 2x   uniform 2x   hybrid-uniform [CI]       vs VLM 2x [CI]%s" % ("          hybrid 1x  vs VLM 1x [CI]" if full1 else ""), flush=True)
    for G in (32, 16, 12, 8):
        for tau in (99, 1.5, 1.0, 0.75):
            call = sched_hybrid(clip, it, e, tau, G); fr = call.mean()
            a = gate_fuse(hold_calls(p, clip, call), parts); u = gate_fuse(hold_calls(p, clip, sched_uniform(clip, fr)), parts)
            d1 = boot(lab, clip, a, u); d2 = boot(lab, clip, a, v2)
            t = "    %3d  %4s  %5.1f%%   %.4f      %.4f       %+.4f [%+.4f,%+.4f]   %+.4f [%+.4f,%+.4f]" % (
                G, "-" if tau == 99 else "%.2f" % tau, 100 * fr, auc(lab, a), auc(lab, u), auc(lab, a) - auc(lab, u), d1[0], d1[1],
                auc(lab, a) - auc(lab, v2), d2[0], d2[1])
            if full1:
                a1 = gate_fuse(hold_calls(z["p1"], clip, call), parts); d3 = boot(lab, clip, a1, v1)
                t += "   %.4f  %+.4f [%+.4f,%+.4f]" % (auc(lab, a1), auc(lab, a1) - auc(lab, v1), d3[0], d3[1])
            print(t, flush=True)
print("DIAG DONE")
