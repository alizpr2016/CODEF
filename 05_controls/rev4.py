"""Reviewer round 4.  Per set: codec evidence alone (no VLM); kappa diagnostics (codec AUC inside the
confident-normal region q<0.1, VLM confident error rates); cost baseline: VLM at 1 fps, held, and CoDEF on the
same 1-fps calls; detection delay / event recall at 5% false alarms for reference, held VLM, CoDEF.  usage: rev4.py ds..."""
import sys, numpy as np
src = open("/home/user/vad/paper19.py").read(); exec(src[:src.index("PART = ")])
NM["nw"] = "NWPU-42"; FPS = {"ped2": 10, "sh": 24, "ub": 30, "av": 25, "nw": 25}
def events(lab, clip):
    ev = []
    for k in np.unique(clip):
        i = np.where(clip == k)[0]; d = np.diff(np.r_[0, lab[i], 0]); st = np.where(d == 1)[0]; en = np.where(d == -1)[0]
        ev += [(i[a], i[b - 1] + 1) for a, b in zip(st, en)]
    return ev
def evstats(lab, ev, s, fa=0.05):
    th = np.quantile(s[lab == 0], 1 - fa); dl = []
    for a, b in ev:
        h = np.where(s[a:b] > th)[0]
        if len(h): dl.append(h[0])
    return len(dl) / len(ev), (np.median(dl) if dl else float("nan")), (np.mean(dl) if dl else float("nan"))
def fps_sched(clip, step):
    c = np.zeros(len(clip), bool)
    for k in np.unique(clip):
        i = np.where(clip == k)[0]; c[i[::step]] = True
    return c
for ds in sys.argv[1:]:
    z = load(ds); lab, clip, cov, it, eb = z["lab"], z["clip"], float(z["cov"]), z["it"], z["eb"]
    both = [(0.62 * cov, z["s95"]), (0.5, z["r"]), (0.62 * cov, z["mb"]), (0.5, eb)]
    ev = sum(w * v for w, v in both) / sum(w for w, _ in both)
    p = z["p"].astype(float); q1 = q1_of(z, ds, lab, clip); ref = cm(q1, clip)
    call = sched_old(clip, it, (z["r"] + eb) / 2, TAU); hp = hold_calls(p, clip, call); co, k = fuse_g(hp, both, "switched")
    print("== %s  frames %d" % (NM[ds], len(lab)), flush=True)
    print("   codec evidence alone (no VLM) AUC %.4f AP %.4f  vs reference %s" % (auc(lab, ev), AP(lab, ev), cmp(lab, clip, ev, ref)), flush=True)
    cn = hp < 0.1; ca = hp > 0.9
    print("   kappa %.3f | confident-normal frames %.1f%% of which anomalous %.1f%% ; confident-anomalous %.1f%% of which normal %.1f%% | codec AUC inside confident-normal %.4f" % (
        k, 100 * cn.mean(), 100 * lab[cn].mean(), 100 * ca.mean(), 100 * (1 - lab[ca].mean()), auc(lab[cn], ev[cn]) if 0 < lab[cn].mean() < 1 else float("nan")), flush=True)
    f1 = fps_sched(clip, FPS[ds]); h1 = hold_calls(p, clip, f1); c1 = fuse_g(h1, both, "switched")[0]
    print("   1 fps (%.2f%% calls): VLM held %.4f  CoDEF on same calls %.4f  (codec gain %s) | CoDEF(trigger, %.2f%%) vs VLM 1fps held %s" % (
        100 * f1.mean(), auc(lab, h1), auc(lab, c1), cmp(lab, clip, c1, h1), 100 * call.mean(), cmp(lab, clip, co, h1)), flush=True)
    EVS = events(lab, clip)
    for nm, s in (("reference (1x, every frame)", ref), ("VLM held (I+trigger)", hp), ("VLM held 1 fps", h1), ("CoDEF", co)):
        r = evstats(lab, EVS, s); print("   %-28s event recall@5%%FA %.3f  median delay %.1f  mean delay %.1f fr  (events %d)" % (nm, r[0], r[1], r[2], len(EVS)), flush=True)
print("REV4 DONE", flush=True)
