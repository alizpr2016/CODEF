"""Compare frame-level codec scalars (paper) with region-level codec evidence (cd_feats.py), alone and
fused with the frozen VLM (switched gate, paper weights); VLM on I-frames only (score held until the
next I-frame); VLM at 1x (Ped2, Avenue).  usage: cd_eval.py ped2|sh|ub|av"""
import json, sys, numpy as np
ds = sys.argv[1]; sys.argv = ["codeft_all.py", "none"]
src = open("/home/user/vad/codeft_all.py").read().split("task = sys.argv[1]")[0]; G = {}; exec(src, G)
auc, ap, channels, boot, NAMES, v4 = G["auc"], G["ap"], G["channels"], G["boot"], G["NAMES"], G["v4"]
cm = v4.causal_mean; ef, ea = v4.ecdf_fit, v4.ecdf_apply
lab, clip, p, pb, b, cov, z = channels(ds)
F = np.load(f"/home/user/vad/cdf/{ds}.npz"); assert len(F["m"]) == len(lab), (len(F["m"]), len(lab))
mb = cm(ea(ef(F["m_tr"]), F["m"]), clip, 7); eb = cm(ea(ef(F["e_tr"]), F["e"]), clip, 7)
def fuse(q, parts, gate="T"):
    num = sum(w * v for w, v in parts); den = sum(w for w, _ in parts); c = num / den
    hi, lo = q > .9, q < .1
    k = auc(np.r_[np.ones(hi.sum()), np.zeros(lo.sum())], np.r_[c[hi], c[lo]]) if min(hi.sum(), lo.sum()) >= 20 else 0.5
    r = max(0.0, 2 * k - 1) if k >= 0.62 else 0.0
    g = {"T": np.maximum(1 - np.abs(2 * q - 1), r * (1 - q)), "1": np.ones_like(q)}[gate]
    return (0.75 * q + g * num) / (0.75 + g * den), k
def line(name, s, base=None, ci=True):
    t = "   %-40s AUC %.4f AP %.4f" % (name, auc(lab, s), ap(lab, s))
    if base is not None:
        t += "  vs %+.4f" % (auc(lab, s) - auc(lab, base))
        if ci: c = boot(lab, clip, s, base, 1000); t += " [%+.4f, %+.4f]" % tuple(c)
    print(t, flush=True)
old = [(0.62 * cov, b["s95"]), (0.5, b["r"])]; new = [(0.62 * cov, mb), (0.5, eb)]; newu = [(0.5, mb), (0.5, eb)]

import os, csv
def key(c, n): return "%d:%d" % (c, n)
vm = {}
if ds == "sh":
    j = json.load(open("/home/user/vad/output/vlm_scores/sh_s1_sample.json")); vm = dict(zip(j["keys"], j["scores"]))
    segs = sorted(json.load(open("/home/user/vad/h/ds/shtech_official/segments.json")), key=lambda s: s["clip_index"])
    assert all(s["clip_index"] == i for i, s in enumerate(segs))
elif ds == "ub":
    man = sorted(csv.DictReader(open("/home/user/vad/ub/test_manifest.csv")), key=lambda r: r["video"])
    for ci, r in enumerate(man):
        f = "/home/user/vad/ub/vlm1x/%s.json" % r["video"]
        if os.path.exists(f):
            for n, v in enumerate(json.load(open(f))["scores"]): vm[key(ci, n)] = v
else:
    one = {"ped2": "/home/user/vad/output/vlm_scores/rm_plain_s1.json", "av": "/home/user/vad/output/vlm_scores/av_s1.0.json"}[ds]
    j = json.load(open(one))["image"]; raw = dict(zip(j["keys"], j["scores"]))
    if ds == "ped2":
        segs = sorted(json.load(open("/home/user/vad/h/qpsweep/qp27/segments.json")), key=lambda s: s["clip_index"]); cid = [s["clip_index"] for s in segs]
    else: cid = list(range(len(np.unique(clip))))
    for c in np.unique(clip):
        for n in range(int((clip == c).sum())): vm[key(c, n)] = raw["%d:%d" % (cid[c], n)]
p1 = np.full(len(p), np.nan)
for c in np.unique(clip):
    for n, r in enumerate(np.where(clip == c)[0]): p1[r] = vm.get(key(c, n), np.nan)
cl_in = [c for c in np.unique(clip) if not np.isnan(p1[clip == c]).any()]
m = np.isin(clip, cl_in)
lab, clip, p, pb, p1 = lab[m], clip[m], p[m], pb[m], p1[m]
b = {k: v[m] for k, v in b.items()}; mb, eb = mb[m], eb[m]; it = F["intra"][m]
old = [(0.62 * cov, b["s95"]), (0.5, b["r"])]; new = [(0.62 * cov, mb), (0.5, eb)]; both = old + new
pb1 = cm(p1, clip, 7)
def held(q):
    o = np.empty_like(q)
    for c in np.unique(clip):
        i = np.where(clip == c)[0]; last = q[i[0]]
        for j in i:
            if it[j]: last = q[j]
            o[j] = last
    return o
pI2, pI1 = held(p), held(p1)
print("== %s %s  clips %d  frames %d  anomalous %d" % (NAMES[ds], "SAMPLE" if ds in ("sh", "ub") else "FULL", len(cl_in), len(lab), lab.sum()))
line("VLM 2x", pb)
s_, k = fuse(pb, old); line("2x CoDEF, frame-level k=%.2f" % k, s_, pb, False)
s_, k = fuse(pb, new); line("2x CoDEF, region-level k=%.2f" % k, s_, pb, False)
line("VLM 1x", pb1, pb, False)
s_, k = fuse(pb1, old); line("1x CoDEF, frame-level k=%.2f" % k, s_, pb1, False)
s_, k = fuse(pb1, new); line("1x CoDEF, region-level k=%.2f" % k, s_, pb1, False)
line("  same, vs 2x VLM", s_, pb)
print(" I-frames, VLM at 2x")
line("I-frame 2x alone", pI2, pb, False)
s_, k = fuse(pI2, new); line("I-frame 2x + region k=%.2f" % k, s_, pb, False)
s_, k = fuse(pI2, both); line("I-frame 2x + frame + region k=%.2f" % k, s_, pb, False)
print(" I-frames, VLM at 1x")
line("I-frame 1x alone", pI1, pb, False)
s_, k = fuse(pI1, old); line("I-frame 1x + frame k=%.2f" % k, s_, pb, False)
s_, k = fuse(pI1, new); line("I-frame 1x + region k=%.2f  vs full 2x" % k, s_, pb)
s_, k = fuse(pI1, both); line("I-frame 1x + frame + region k=%.2f  vs full 2x" % k, s_, pb)
print("S1X EVAL DONE", ds)
