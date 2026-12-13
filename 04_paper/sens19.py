"""Weight sensitivity of CoDEF (row 19 schedule, switched gate), Qwen 2x, point AUC on all four sets;
plus motion-only / coefficient-only on UBnormal."""
import numpy as np, itertools
src = open("/home/user/vad/paper19.py").read(); exec(src[:src.index("PART = ")])

def fuse_w(q, z, cov, eb, wq, wm, wr):
    parts = [(wm * cov, z["s95"]), (wr, z["r"]), (wm * cov, z["mb"]), (wr, eb)]
    num = sum(w * v for w, v in parts); den = sum(w for w, _ in parts)
    k = kappa(q, parts); rho = (2 * k - 1) if k >= 0.62 else 0.0
    g = np.maximum(1 - np.abs(2 * q - 1), rho * (1 - q))
    return (wq * q + g * num) / (wq + g * den)

for ds in ("ped2", "sh", "ub", "av"):
    z = load(ds); lab, clip, cov, it, eb = z["lab"], z["clip"], float(z["cov"]), z["it"], z["eb"]
    call = sched_old(clip, it, (z["r"] + eb) / 2, TAU); hp = hold_calls(z["p"], clip, call)
    base = auc(lab, fuse_w(hp, z, cov, eb, 0.75, 0.62, 0.50)); A = []
    for wq, wm, wr in itertools.product((0.5, 0.75, 1.0), (0.31, 0.62, 0.93), (0.25, 0.5, 0.75)):
        A.append(auc(lab, fuse_w(hp, z, cov, eb, wq, wm, wr)))
    A = np.array(A)
    print("%s base %.4f  grid min %.4f max %.4f  max|dev| %.4f" % (NM[ds], base, A.min(), A.max(), np.abs(A - base).max()), flush=True)
    if ds == "ub":
        fr = [(0.62 * cov, z["s95"]), (0.5, z["r"])]; reg = [(0.62 * cov, z["mb"]), (0.5, eb)]
        print("  ub motion-only %.4f  coeff-only %.4f" % (auc(lab, fuse_g(hp, [fr[0], reg[0]], "switched")[0]),
              auc(lab, fuse_g(hp, [fr[1], reg[1]], "switched")[0])), flush=True)
print("SENS DONE", flush=True)
