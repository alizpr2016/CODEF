"""Why ShanghaiTech gains least: event lengths, call spacing, where the hold loses, crowd scenes."""
import numpy as np, json
src = open("/home/user/vad/paper19.py").read(); exec(src[:src.index("PART = ")])
for ds in ("ped2", "sh", "ub", "av"):
    z = load(ds); lab, clip, cov, it, eb = z["lab"], z["clip"], float(z["cov"]), z["it"], z["eb"]
    call = sched_old(clip, it, (z["r"] + eb) / 2, TAU)
    q1 = q1_of(z, ds, lab, clip); v1 = cm(q1, clip); p = z["p"]; hp = hold_calls(p, clip, call)
    both = [(0.62 * cov, z["s95"]), (0.5, z["r"]), (0.62 * cov, z["mb"]), (0.5, eb)]
    main, k = fuse_g(hp, both, "switched")
    ev, gaps, near = [], [], np.zeros(len(lab), bool)
    for c in np.unique(clip):
        i = np.where(clip == c)[0]; l = lab[i]; d = np.flatnonzero(np.diff(np.r_[0, l, 0]))
        ev += list(d[1::2] - d[0::2]); ci = np.flatnonzero(call[i]); gaps += list(np.diff(ci))
        for t in np.flatnonzero(np.diff(l)) + 1: near[i[max(0, t - 16):t + 16]] = True
    def a(m, s): return auc(lab[m], s[m]) if 0 < lab[m].mean() < 1 else np.nan
    print("%-12s events %4d  median len %5.0f  p10 %4.0f  call gap median %4.1f  anom %4.1f%%  near-change %4.1f%%" % (
        NM[ds], len(ev), np.median(ev), np.percentile(ev, 10), np.median(gaps), 100 * lab.mean(), 100 * near.mean()), flush=True)
    for nm, m in (("near change", near), ("elsewhere", ~near)):
        print("   %-11s ref1x %.3f  held %.3f  CoDEF %.3f" % (nm, a(m, v1), a(m, hp), a(m, main)), flush=True)
print("WHY DONE", flush=True)
