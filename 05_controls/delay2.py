"""Triggered vs evenly spaced calls at the same budget (tau 0.5), event level, all five sets, Qwen3-VL CoDEF scores.
At frame-level false-alarm rates of 1% and 5% (threshold on normal frames of each set): event recall; detection delay
(s) on the events BOTH schedules detect, median and mean of the paired difference trigger - uniform, with a paired
bootstrap over clips (2000, seed 0); recall on short events (<= 2 s)."""
import numpy as np
src = open("/home/user/vad/paper19.py").read(); exec(src[:src.index("PART = ")])
NM["nw"] = "NWPU-42"; FPS = {"ped2": 10, "sh": 24, "ub": 30, "av": 25, "nw": 25}
def events(lab, clip):
    ev = []
    for k in np.unique(clip):
        i = np.where(clip == k)[0]; d = np.diff(np.r_[0, lab[i], 0]); st = np.where(d == 1)[0]; en = np.where(d == -1)[0]
        ev += [(k, i[a], i[b - 1] + 1) for a, b in zip(st, en)]
    return ev
def first_hit(s, th, a, b):
    h = np.where(s[a:b] > th)[0]; return h[0] if len(h) else -1
for ds in ("ped2", "sh", "ub", "av", "nw"):
    z = load(ds); lab, clip, cov, it, eb = z["lab"], z["clip"], float(z["cov"]), z["it"], z["eb"]; f = FPS[ds]
    both = [(0.62 * cov, z["s95"]), (0.5, z["r"]), (0.62 * cov, z["mb"]), (0.5, eb)]; p = z["p"].astype(float)
    c = sched_old(clip, it, (z["r"] + eb) / 2, TAU); u = sched_uniform(clip, c.mean())
    st = fuse_g(hold_calls(p, clip, c), both, "switched")[0]; su = fuse_g(hold_calls(p, clip, u), both, "switched")[0]
    ev = events(lab, clip); evc = np.array([e[0] for e in ev]); short = np.array([(e[2] - e[1]) <= 2 * f for e in ev])
    print("== %s  events %d (short %d)  calls %.2f%%" % (NM[ds], len(ev), short.sum(), 100 * c.mean()), flush=True)
    for fa in (0.01, 0.05):
        ht, hu = np.quantile(st[lab == 0], 1 - fa), np.quantile(su[lab == 0], 1 - fa)
        dt = np.array([first_hit(st, ht, a, b) for _, a, b in ev]); du = np.array([first_hit(su, hu, a, b) for _, a, b in ev])
        jt = (dt >= 0) & (du >= 0); diff = (dt - du) / f
        cl = np.unique(evc); rng = np.random.default_rng(0); bm, br = [], []
        for _ in range(2000):
            sel = np.concatenate([np.where(evc == k)[0] for k in rng.choice(cl, len(cl))])
            j = sel[jt[sel]]
            if len(j): bm.append(diff[j].mean())
            br.append((dt[sel] >= 0).mean() - (du[sel] >= 0).mean())
        ml, mh = np.percentile(bm, [2.5, 97.5]); rl, rh = np.percentile(br, [2.5, 97.5])
        srt = (dt[short] >= 0).mean() if short.any() else float("nan"); sru = (du[short] >= 0).mean() if short.any() else float("nan")
        print("   FA %2d%%  recall trig %.3f unif %.3f diff %+.3f [%+.3f,%+.3f] | both-detected %d: median delay trig %.2f unif %.2f s, "
              "mean diff %+.2f s [%+.2f,%+.2f] | short recall trig %.3f unif %.3f" % (
              100 * fa, (dt >= 0).mean(), (du >= 0).mean(), (dt >= 0).mean() - (du >= 0).mean(), rl, rh, jt.sum(),
              np.median(dt[jt]) / f, np.median(du[jt]) / f, diff[jt].mean(), ml, mh, srt, sru), flush=True)
print("DELAY2 DONE", flush=True)
