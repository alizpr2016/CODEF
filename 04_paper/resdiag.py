"""Why is the codec contribution smaller on high-resolution sets?  Per set: block count, raw region-score
saturation on normal frames, AUC of each evidence alone, kappa, gate, codec gain over the held VLM."""
import numpy as np
src = open("/home/user/vad/paper19.py").read(); exec(src[:src.index("PART = ")])
NM["nw"] = "NWPU-42"
RES = {"ped2": (360, 240), "av": (640, 360), "sh": (856, 480), "ub": (1280, 720), "nw": (1920, 1080)}
for ds in ("ped2", "av", "sh", "ub", "nw"):
    z = load(ds); lab, clip, cov, it, eb = z["lab"], z["clip"], float(z["cov"]), z["it"], z["eb"]
    F = np.load("/home/user/vad/cdf/%s.npz" % ds)
    W, H = RES[ds]; nb = -(-W // 32) * -(-H // 32)
    both = [(0.62 * cov, z["s95"]), (0.5, z["r"]), (0.62 * cov, z["mb"]), (0.5, eb)]
    ev = sum(w * v for w, v in both) / sum(w for w, _ in both)
    call = sched_old(clip, it, (z["r"] + eb) / 2, TAU); hp = hold_calls(z["p"].astype(float), clip, call)
    main, k = fuse_g(hp, both, "switched"); r = (2 * k - 1) if k >= 0.62 else 0.0
    g = np.maximum(1 - np.abs(2 * hp - 1), r * (1 - hp))
    mn = F["m"][lab == 0]; en = F["e"][lab == 0]; ma = F["m"][lab == 1]; ea_ = F["e"][lab == 1]
    print("== %-12s %4dx%-4d blocks %4d  anom %.1f%%  calls %.2f%%" % (NM[ds], W, H, nb, 100 * lab.mean(), 100 * call.mean()), flush=True)
    print("   raw region score (top-3 mid-rank)  m: normal median %.3f  anomalous %.3f | e: normal %.3f anomalous %.3f | m>0.95 on normal %.1f%%" % (
        np.median(mn), np.median(ma), np.median(en), np.median(ea_), 100 * (mn > 0.95).mean()), flush=True)
    print("   evidence alone AUC: s95 %.3f  r %.3f  m %.3f  e %.3f  all %.3f | raw m %.3f raw e %.3f" % (
        auc(lab, z["s95"]), auc(lab, z["r"]), auc(lab, z["mb"]), auc(lab, eb), auc(lab, ev), auc(lab, F["m"]), auc(lab, F["e"])), flush=True)
    print("   VLM2x %.4f held %.4f CoDEF %.4f  codec gain %s | kappa %.3f rho %.2f gate %.3f open>0.5 %.1f%% confident q %.1f%%" % (
        auc(lab, cm(z["p"].astype(float), clip)), auc(lab, hp), auc(lab, main), cmp(lab, clip, main, hp), k, r, g.mean(), 100 * (g > .5).mean(),
        100 * ((hp < .1) | (hp > .9)).mean()), flush=True)
print("RESDIAG DONE", flush=True)
