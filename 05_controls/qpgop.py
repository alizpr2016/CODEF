#!/usr/bin/env python3
"""Ped2 robustness of the full CoDEF (frame + region evidence, residual trigger, held 2x VLM, continuous rho) to the
encoder: QP 22-42 (hierarchical-B, intra period 32) and GOP structure (hierarchical-B with intra period 8 / 32,
low-delay P with intra period 32).  Same VLM scores and constants; references and ECDFs rebuilt from each
configuration's own normal training streams.  Reference: VLM 1x on every frame.  Paired clip bootstrap 2000."""
import glob, json, os, sys, numpy as np
src = open("/home/user/vad/paper19.py").read(); exec(src[:src.index("PART = ")]); load_ds = load
sys.argv = ["codeft_all.py", "none"]; G = {}; exec(open("/home/user/vad/codeft_all.py").read().split("task = sys.argv[1]")[0], G)
v4, vf = G["v4"], G["vf"]; ef, ea, cmv = v4.ecdf_fit, v4.ecdf_apply, v4.causal_mean
cdf = open("/home/user/vad/cd_feats.py").read(); cdf = cdf[cdf.index("def pool"):cdf.index("trf = sorted")]
K, NREF, TOPK = 4, 1500, 3; exec(cdf)
H = "/home/user/vad/h"
segs = sorted(json.load(open(f"{H}/qpsweep/qp27/segments.json")), key=lambda s: s["clip_index"])
ORDER = [("clip%03d" % s["clip_index"], s["count"]) for s in segs]
z0 = load_ds("ped2"); lab, p = z0["lab"], z0["p"].astype(float); ref1 = cm(q1_of(z0, "ped2", lab, z0["clip"]), z0["clip"])
sizes = json.load(open(f"{H}/ds/v4qp/sizes.json"))
def region(base):
    global rng
    rng = np.random.default_rng(0)
    L = [load(f) for f in sorted(glob.glob(f"{base}_train/*.npz"))]
    halves = [[i for i in range(len(L)) if i % 2 == h] for h in (0, 1)]
    R = {ch: [ref(np.concatenate([L[i][j][~L[i][2]] for i in hv])) for hv in halves] for j, ch in ((0, "m"), (1, "e"))}
    mtr = np.concatenate([carry(score(mm, R["m"][1 - (i % 2)]), it) for i, (mm, ee, it) in enumerate(L)])
    etr = np.concatenate([carry(score(ee, R["e"][1 - (i % 2)]), it) for i, (mm, ee, it) in enumerate(L)])
    tef = {os.path.basename(f)[:-4]: f for f in glob.glob(f"{base}_test/*.npz")}; M, E, I = [], [], []
    for tag, n in ORDER:
        mm, ee, it = load(tef[tag], n)
        M.append(carry((score(mm, R["m"][0]) + score(mm, R["m"][1])) / 2, it)); E.append(carry((score(ee, R["e"][0]) + score(ee, R["e"][1])) / 2, it)); I.append(it)
    return np.concatenate(M), np.concatenate(E), np.concatenate(I), mtr, etr
cfgs = [("QP%d" % q, f"{H}/ds/v4qp/qp{q}") for q in (22, 27, 32, 35, 37, 42)] + \
       [("GOP " + t, f"{H}/ds/v4gop/{t}") for t in ("hierB_k8", "hierB_k32", "ldP_k32")]
for name, base in cfgs:
    te, clip = v4.collect(base + "_test", ORDER); tr, trclip = v4.collect(base + "_train")
    assert len(clip) == len(lab), (name, len(clip), len(lab))
    cov, zz = vf.prep(tr, trclip, te, clip); b = {k: cmv(v, clip, 7) for k, v in zz.items()}
    m, e, it, mtr, etr = region(base); mb = cmv(ea(ef(mtr), m), clip, 7); eb = cmv(ea(ef(etr), e), clip, 7)
    if name == "QP27":
        print("   check vs paper features: max|s95 diff| %.2e  max|eb diff| %.2e  max|mb diff| %.2e" % (
            np.abs(b["s95"] - z0["s95"]).max(), np.abs(eb - z0["eb"]).max(), np.abs(mb - z0["mb"]).max()), flush=True)
    both = [(0.62 * cov, b["s95"]), (0.5, b["r"]), (0.62 * cov, mb), (0.5, eb)]
    call = sched_old(clip, it, (b["r"] + eb) / 2, TAU); hp = hold_calls(p, clip, call)
    s, k = fuse_g(hp, both, "switched")
    print("%-14s calls %5.2f%%  CoDEF AUC %.4f AP %.4f  kappa %.3f  vs VLM1x %s  vs held VLM %s  size %s" % (
        name, 100 * call.mean(), auc(lab, s), AP(lab, s), k, cmp(lab, clip, s, ref1), cmp(lab, clip, s, hp),
        sizes.get(name[2:], "-") if name.startswith("QP") else "-"), flush=True)
print("QPGOP DONE", flush=True)
