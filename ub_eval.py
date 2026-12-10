"""UBnormal, pre-registered: frozen VLM vs CoDEF (fixed) vs CoDEF-G (gate A, B).
Weights, window and gates are the paper's, untouched.  ECDFs fitted on the 186
official normal training videos.  Clip bootstrap, 2000 resamples, seed 0."""
import csv, importlib.util, json, os, sys
import numpy as np

H = os.path.expanduser("~")
UB = "/home/user/vad/ub"
spec = importlib.util.spec_from_file_location("vf", f"{H}/v4final.py")
vf = importlib.util.module_from_spec(spec)
_o = sys.stdout; sys.stdout = open(os.devnull, "w"); spec.loader.exec_module(vf); sys.stdout = _o
v4, auc, ap = vf.v4, vf.auc, vf.ap
W, WS, WR = 7, 0.62, 0.50

man = list(csv.DictReader(open(f"{UB}/test_manifest.csv")))
man.sort(key=lambda r: r["video"])
order = [(r["video"], int(r["frames"])) for r in man]
te, teclip = v4.collect(f"{UB}/feat/test", order)
tr, trclip = v4.collect(f"{UB}/feat/train")
p, lab, keep_clip = [], [], []
bad = 0; short = 0
for ci, (v, T) in enumerate(order):
    n = int((teclip == ci).sum())
    g = [int(c) for c in open(f"{UB}/gt/{v}.txt").read().strip()]
    s = json.load(open(f"{UB}/vlm/{v}.json")); bad += s["unparsed"]
    m = min(n, len(g), len(s["scores"]))
    short += (n - m) + (len(s["scores"]) - m)
    p += s["scores"][:m]; lab += g[:m]
    keep_clip += [ci] * m
# align codec rows to the kept frames (first m of each clip)
idx = np.concatenate([np.where(teclip == ci)[0][:int((np.array(keep_clip) == ci).sum())]
                      for ci in range(len(order))])
te = {k: v[idx] for k, v in te.items()}; teclip = teclip[idx]
p = np.array(p, float); lab = np.array(lab, int)
print("UBnormal test: %d videos, %d frames (%.1f%% anomalous), train %d videos / %d frames; "
      "unparsed VLM %d, trimmed %d" % (len(order), len(lab), 100 * lab.mean(),
                                         len(np.unique(trclip)), len(trclip), bad, short))

cov, z = vf.prep(tr, trclip, te, teclip)
pb = v4.causal_mean(p, teclip, W)
bs = v4.causal_mean(z["s95"], teclip, W); br = v4.causal_mean(z["r"], teclip, W)
a = WS * cov


def fuse(g=None, parts=("s", "r")):
    g = np.ones_like(pb) if g is None else g
    num = 0.75 * pb; den = 0.75
    if "s" in parts:
        num = num + g * a * bs; den = den + g * a
    if "r" in parts:
        num = num + g * WR * br; den = den + g * WR
    return num / den


q = np.clip(pb, 1e-6, 1 - 1e-6)
gA = 1 - np.abs(2 * pb - 1)
gB = -(q * np.log2(q) + (1 - q) * np.log2(1 - q))
rows = [("Frozen VLM", pb), ("VLM+normalised MV", fuse(parts=("s",))),
        ("VLM+coefficient", fuse(parts=("r",))), ("CoDEF (fixed)", fuse()),
        ("CoDEF-G (gate A)", fuse(gA)), ("CoDEF-G (gate B)", fuse(gB)),
        ("s95 alone", bs), ("r alone", br)]
rng = np.random.default_rng(0); cl = np.unique(teclip)
picks = [np.concatenate([np.where(teclip == c)[0] for c in rng.choice(cl, len(cl), replace=True)])
         for _ in range(2000)]
print("coverage %.3f\n  %-20s %7s %7s   %s" % (cov, "row", "AUC", "AP", "paired 95% CI vs frozen VLM"))
for tag, f in rows:
    line = "  %-20s %.4f  %.4f" % (tag, auc(lab, f), ap(lab, f))
    if tag not in ("Frozen VLM", "s95 alone", "r alone"):
        d = [auc(lab[i], f[i]) - auc(lab[i], pb[i]) for i in picks]
        lo, hi = np.percentile(d, [2.5, 97.5])
        line += "   %+.4f [%+.4f, %+.4f]%s" % (auc(lab, f) - auc(lab, pb), lo, hi,
                                               "" if lo <= 0 <= hi else "  *")
    print(line, flush=True)
print("  raw VLM (unsmoothed) %.4f" % auc(lab, p))

scene = np.array([order[c][0].split("_")[2] for c in teclip])
worse = {"fixed": 0, "gateA": 0}; tot = 0
for sc in sorted(set(scene), key=int):
    m = scene == sc
    if len(set(lab[m])) < 2:
        continue
    tot += 1
    worse["fixed"] += auc(lab[m], rows[3][1][m]) < auc(lab[m], pb[m])
    worse["gateA"] += auc(lab[m], rows[4][1][m]) < auc(lab[m], pb[m])
print("scenes with both classes: %d; below VLM -> fixed %d, gate A %d" % (tot, worse["fixed"], worse["gateA"]))
