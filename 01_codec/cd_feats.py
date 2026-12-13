"""Region-level compressed-domain evidence.  For every 32-px block (4x4 grid cells) and every scene,
the distribution of the pooled motion magnitude (max, reference-distance normalised) and of the
coefficient density (mean) over normal training frames; a frame scores the mean of its 3 most
unusual blocks (mid-rank ECDF of the block's own normal distribution).  Training frames are scored
with references built from the other half of the scene's training videos (cross-fitting); test
frames with the average over both halves.  All-intra pictures carry the previous score.
Writes /home/user/vad/cdf/{ds}.npz with per-frame test arrays aligned to codeft_all.channels(ds),
training frame scores, and the intra flag.  usage: cd_feats.py ped2|sh|ub|av"""
import csv, glob, json, os, sys, numpy as np
ds = sys.argv[1]; H = "/home/user/vad/h"; V = "/home/user/vad"; K = 4; NREF = 1500; TOPK = 3
rng = np.random.default_rng(0)
if ds == "ped2":
    segs = sorted(json.load(open(f"{H}/qpsweep/qp27/segments.json")), key=lambda s: s["clip_index"])
    order = [("clip%03d" % s["clip_index"], s["count"]) for s in segs]; TE, TR = f"{H}/ds/v4/ped2_test", f"{H}/ds/v4/ped2_train"
    sc_te = lambda t: "0"; sc_tr = lambda t: "0"
elif ds == "sh":
    segs = sorted(json.load(open(f"{H}/ds/shtech_official/segments.json")), key=lambda s: s["clip_index"])
    order = [("clip%03d" % s["clip_index"], s["count"]) for s in segs]; TE, TR = f"{H}/ds/v4/sh_test", f"{H}/ds/v4/sh_train"
    m = {"clip%03d" % s["clip_index"]: s["clip"][:2] for s in segs}; sc_te = lambda t: m[t]; sc_tr = lambda t: t[:2]
elif ds == "ub":
    man = sorted(csv.DictReader(open(f"{V}/ub/test_manifest.csv")), key=lambda r: r["video"])
    order = [(r["video"], int(r["frames"])) for r in man]; TE, TR = f"{V}/ub/feat/test", f"{V}/ub/feat/train"
    sc = lambda t: t.split("_scene_")[1].split("_")[0]; sc_te = sc_tr = sc
else:
    names = sorted(f[:-5] for f in os.listdir(f"{V}/av/vlm") if f.endswith(".json"))
    order = [(n, json.load(open(f"{V}/av/vlm/{n}.json"))["frames"]) for n in names]; TE, TR = f"{V}/av/feat/test", f"{V}/av/feat/train"
    sc_te = lambda t: "0"; sc_tr = lambda t: "0"
def pool(g, op):
    T, h, w = g.shape; hh, ww = -(-h // K) * K, -(-w // K) * K
    x = np.zeros((T, hh, ww), np.float32); x[:, :h, :w] = g
    x = x.reshape(T, hh // K, K, ww // K, K)
    return (x.max(axis=(2, 4)) if op == "max" else x.mean(axis=(2, 4))).reshape(T, -1)
def load(path, n=None):
    z = np.load(path); T = z["mv"].shape[0] if n is None else min(n, z["mv"].shape[0])
    it = np.asarray(z["intra"][:T], np.float32).reshape(T, -1).mean(1) > 0.99
    return pool(np.asarray(z["mv"][:T], np.float32), "max"), pool(np.asarray(z["re"][:T], np.float32), "mean"), it
def ref(frames):
    if len(frames) > NREF: frames = frames[rng.choice(len(frames), NREF, replace=False)]
    return np.sort(frames, axis=0)
def score(x, R):
    u = np.empty_like(x)
    for c in range(x.shape[1]):
        lo = np.searchsorted(R[:, c], x[:, c], "left"); hi = np.searchsorted(R[:, c], x[:, c], "right")
        u[:, c] = (lo + 0.5 * (hi - lo)) / len(R)
    return np.sort(u, axis=1)[:, -TOPK:].mean(1)
def carry(v, it):
    v = v.copy()
    for t in range(1, len(v)):
        if it[t]: v[t] = v[t - 1]
    return v
trf = sorted(glob.glob(f"{TR}/*.npz")); tef = {os.path.basename(f)[:-4]: f for f in glob.glob(f"{TE}/*.npz")}
scenes = sorted(set(sc_tr(os.path.basename(f)[:-4]) for f in trf))
TEST = {}; TRS = {"m": [], "e": []}
for s in scenes:
    fs = [f for f in trf if sc_tr(os.path.basename(f)[:-4]) == s]
    L = [load(f) for f in fs]
    halves = [[i for i in range(len(L)) if i % 2 == h] for h in (0, 1)]
    if not halves[1]: halves[1] = halves[0]
    R = {ch: [ref(np.concatenate([L[i][j][~L[i][2]] for i in hv])) for hv in halves] for j, ch in ((0, "m"), (1, "e"))}
    for i, (mm, ee, it) in enumerate(L):
        h = 1 - (i % 2) if len(fs) > 1 else 0
        TRS["m"].append(carry(score(mm, R["m"][h]), it)); TRS["e"].append(carry(score(ee, R["e"][h]), it))
    for tag, n in order:
        if sc_te(tag) != s or tag not in tef: continue
        mm, ee, it = load(tef[tag], n)
        TEST[tag] = (carry((score(mm, R["m"][0]) + score(mm, R["m"][1])) / 2, it),
                     carry((score(ee, R["e"][0]) + score(ee, R["e"][1])) / 2, it), it)
    print("scene", s, "train files", len(fs), flush=True)
miss = [t for t, _ in order if t not in TEST]
m_te = np.concatenate([TEST[t][0] for t, _ in order if t in TEST]); e_te = np.concatenate([TEST[t][1] for t, _ in order if t in TEST])
it_te = np.concatenate([TEST[t][2] for t, _ in order if t in TEST])
os.makedirs(f"{V}/cdf", exist_ok=True)
np.savez(f"{V}/cdf/{ds}.npz", m=m_te, e=e_te, intra=it_te, m_tr=np.concatenate(TRS["m"]), e_tr=np.concatenate(TRS["e"]))
print("CDF DONE", ds, "test frames", len(m_te), "missing test files", miss[:5], len(miss), flush=True)
