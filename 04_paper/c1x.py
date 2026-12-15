"""CoDEF with the VLM at 1x (native) vs 2x on the same calls; and the per-frame VLM 1x vs 2x.  Paired clip bootstrap 2000, seed 0."""
import os, sys, numpy as np
src = open("/home/user/vad/paper19.py").read(); exec(src[:src.index("PART = ")])
NM["nw"] = "NWPU"
for ds in sys.argv[1:]:
    z = load(ds); lab, clip, cov, it, eb = z["lab"], z["clip"], float(z["cov"]), z["it"], z["eb"]
    call = sched_old(clip, it, (z["r"] + eb) / 2, TAU)
    both = [(0.62 * cov, z["s95"]), (0.5, z["r"]), (0.62 * cov, z["mb"]), (0.5, eb)]
    q1 = q1_of(z, ds, lab, clip)
    c2, k2 = fuse_g(hold_calls(z["p"], clip, call), both, "switched")
    c1, k1 = fuse_g(hold_calls(q1, clip, call), both, "switched")
    v2, v1 = cm(z["p"], clip), cm(q1, clip)
    print("== %-12s VLM every frame 1x %.4f 2x %.4f (2x-1x %s) | CoDEF 1x %.4f (k %.3f) 2x %.4f (k %.3f) (2x-1x %s) | CoDEF1x - VLM1x %s" % (
        NM[ds], auc(lab, v1), auc(lab, v2), cmp(lab, clip, v2, v1), auc(lab, c1), k1, auc(lab, c2), k2, cmp(lab, clip, c2, c1),
        cmp(lab, clip, c1, v1)), flush=True)
print("C1X DONE", flush=True)
