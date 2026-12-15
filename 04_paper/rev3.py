"""Reviewer round 3. Part K: kappa threshold sweep 0.55-0.70, continuous rho, 2-fold kappa (estimated on the other half of
the clips).  Part E: event-level comparison of trigger vs evenly spaced calls at equal budget (tau 0.25/0.5/1.0):
event recall at 5% false-alarm rate, median detection delay, recall on short events (<= 50 frames).  usage: rev3.py ds..."""
import sys, numpy as np
src = open("/home/user/vad/paper19.py").read(); exec(src[:src.index("PART = ")])
NM["nw"] = "NWPU-42"
def fuse_r(q, parts, rho):
    num = sum(w * v for w, v in parts); den = sum(w for w, _ in parts)
    g = np.maximum(1 - np.abs(2 * q - 1), rho * (1 - q)); return (0.75 * q + g * num) / (0.75 + g * den)
def events(lab, clip):
    ev = []
    for k in np.unique(clip):
        i = np.where(clip == k)[0]; l = lab[i]; d = np.diff(np.r_[0, l, 0]); st = np.where(d == 1)[0]; en = np.where(d == -1)[0]
        ev += [(i[a], i[b - 1] + 1) for a, b in zip(st, en)]
    return ev
def evstats(lab, ev, s, fa=0.05):
    th = np.quantile(s[lab == 0], 1 - fa); det, dl, sh, shd = 0, [], 0, 0
    for a, b in ev:
        h = np.where(s[a:b] > th)[0]; short = (b - a) <= 50; sh += short
        if len(h): det += 1; dl.append(h[0]); shd += short
    return det / len(ev), (np.median(dl) if dl else float("nan")), (shd / sh if sh else float("nan")), sh
for ds in sys.argv[1:]:
    z = load(ds); lab, clip, cov, it, eb = z["lab"], z["clip"], float(z["cov"]), z["it"], z["eb"]
    both = [(0.62 * cov, z["s95"]), (0.5, z["r"]), (0.62 * cov, z["mb"]), (0.5, eb)]
    p = z["p"].astype(float); call = sched_old(clip, it, (z["r"] + eb) / 2, TAU); hp = hold_calls(p, clip, call)
    k = kappa(hp, both); base = auc(lab, fuse_g(hp, both, "switched")[0])
    print("== %s  kappa %.3f  CoDEF %.4f" % (NM[ds], k, base), flush=True)
    row = []
    for t in np.arange(0.55, 0.7001, 0.01):
        rho = (2 * k - 1) if k >= t else 0.0; row.append("%.2f:%.4f" % (t, auc(lab, fuse_r(hp, both, rho))))
    print("   threshold sweep  " + "  ".join(row), flush=True)
    print("   continuous rho=max(0,2k-1) %.4f  | rho=0 %.4f" % (auc(lab, fuse_r(hp, both, max(0, 2 * k - 1))), auc(lab, fuse_r(hp, both, 0.0))), flush=True)
    cl = np.unique(clip); A = np.isin(clip, cl[::2]); S = np.empty(len(lab)); ks = []
    for est, app in ((A, ~A), (~A, A)):
        kk = kappa(hp[est], [(w, v[est]) for w, v in both]); ks.append(kk); rho = (2 * kk - 1) if kk >= 0.62 else 0.0
        S[app] = fuse_r(hp[app], [(w, v[app]) for w, v in both], rho)
    print("   2-fold kappa (other half of clips) %.3f/%.3f  AUC %.4f  vs whole-stream %s" % (ks[0], ks[1], auc(lab, S), cmp(lab, clip, S, fuse_g(hp, both, "switched")[0])), flush=True)
    ev = events(lab, clip); print("   events %d" % len(ev), flush=True)
    for tau in (1.0, 0.5, 0.25):
        c = sched_old(clip, it, (z["r"] + eb) / 2, tau); u = sched_uniform(clip, c.mean())
        st = fuse_g(hold_calls(p, clip, c), both, "switched")[0]; su = fuse_g(hold_calls(p, clip, u), both, "switched")[0]
        a, b = evstats(lab, ev, st), evstats(lab, ev, su)
        print("   tau %.2f calls %5.2f%%  AUC trig %.4f unif %.4f | event recall@5%%FA trig %.3f unif %.3f | median delay trig %s unif %s fr | short-event recall trig %.3f unif %.3f (n=%d)" % (
            tau, 100 * c.mean(), auc(lab, st), auc(lab, su), a[0], b[0], a[1], b[1], a[2], b[2], a[3]), flush=True)
print("REV3 DONE", flush=True)
