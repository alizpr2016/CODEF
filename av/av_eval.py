"""CUHK Avenue, held-out test.  FROZEN before any Avenue score was examined.
Rows: frozen VLM; ungated s+r; CoDEF (g=1-|2p-1|); CoDEF-R (g=max(1-|2p-1|, rho(1-p)),
rho=max(0,2*kappa-1), kappa = AUC of the codec score separating pb>0.9 from pb<0.1 frames,
pooled over the unlabelled Avenue test stream).  Weights 0.75/0.62*cov/0.50, window 7,
ECDF on the 16 normal training videos.  Paired clip bootstrap, 2000 resamples, seed 0."""
import csv, importlib.util, json, os, sys
import numpy as np
H = os.path.expanduser("~"); AV = "/home/user/vad/av"
spec = importlib.util.spec_from_file_location("vf", f"{H}/v4final.py")
vf = importlib.util.module_from_spec(spec)
_o = sys.stdout; sys.stdout = open(os.devnull, "w"); spec.loader.exec_module(vf); sys.stdout = _o
v4, auc, ap = vf.v4, vf.auc, vf.ap
names = sorted(f[:-5] for f in os.listdir(f"{AV}/vlm") if f.endswith(".json"))
J = {n: json.load(open(f"{AV}/vlm/{n}.json")) for n in names}
order = [(n, J[n]["frames"]) for n in names]
gt = [int(float(r["label"])) for r in csv.DictReader(open("/home/user/vad/data/avenue/ground_truth.csv"))]
assert len(gt) == sum(t for _, t in order), (len(gt), sum(t for _, t in order))
te, teclip = v4.collect(f"{AV}/feat/test", order)
tr, trclip = v4.collect(f"{AV}/feat/train")
p, lab, idx = [], [], []; off = 0
for ci, (n, T) in enumerate(order):
    rows = np.where(teclip == ci)[0]; m = min(len(rows), T)
    idx += list(rows[:m]); p += J[n]["scores"][:m]; lab += gt[off:off + m]; off += T
idx = np.array(idx); te = {k: v[idx] for k, v in te.items()}; teclip = teclip[idx]
p = np.array(p, float); lab = np.array(lab, int)
print("Avenue test: %d videos, %d frames (%.1f%% anomalous), unparsed VLM %d; train %d videos" %
      (len(order), len(lab), 100 * lab.mean(), sum(J[n]["unparsed"] for n in names), len(np.unique(trclip))))
cov, z = vf.prep(tr, trclip, te, teclip)
pb = v4.causal_mean(p, teclip, 7)
bs = v4.causal_mean(z["s95"], teclip, 7); br = v4.causal_mean(z["r"], teclip, 7)
a = 0.62 * cov; num, den = a * bs + 0.5 * br, a + 0.5; c = num / den
hi, lo = pb > .9, pb < .1
kappa = auc(np.r_[np.ones(hi.sum()), np.zeros(lo.sum())], np.r_[c[hi], c[lo]]) if hi.sum() >= 20 and lo.sum() >= 20 else 0.5
rho = max(0.0, 2 * kappa - 1)
gA = 1 - np.abs(2 * pb - 1)
f = lambda g: (0.75 * pb + g * num) / (0.75 + g * den)
rows = [("Frozen VLM", pb), ("ungated s+r", f(np.ones_like(pb))), ("CoDEF", f(gA)),
        ("CoDEF-R", f(np.maximum(gA, rho * (1 - pb))))]
print("coverage %.3f  confident frames hi %d lo %d  kappa %.4f  rho %.4f" % (cov, hi.sum(), lo.sum(), kappa, rho))
rng = np.random.default_rng(0); cl = np.unique(teclip); ix = {k: np.where(teclip == k)[0] for k in cl}
picks = [np.concatenate([ix[k] for k in rng.choice(cl, len(cl))]) for _ in range(2000)]
for t, s in rows:
    line = "  %-12s AUC %.4f  AP %.4f" % (t, auc(lab, s), ap(lab, s))
    if t != "Frozen VLM":
        d = [auc(lab[i], s[i]) - auc(lab[i], pb[i]) for i in picks]
        line += "   vs VLM %+.4f [%+.4f, %+.4f]" % (auc(lab, s) - auc(lab, pb), *np.percentile(d, [2.5, 97.5]))
    print(line, flush=True)
print("  raw VLM (unsmoothed) AUC %.4f" % auc(lab, p))
