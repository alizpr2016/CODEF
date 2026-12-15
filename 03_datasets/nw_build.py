"""NWPU Campus (NWPU (scenes with training video): first test video of each of 43 scenes) -> cdf/nl_nw.npz in the same layout as the
other benchmarks (lab, clip, p = Qwen 2x, p1 = Qwen 1x, intra, s95, r, mb, eb, cov), plus cdf/gem_nw.npz
(Gemma 2x) when available.  Frame-level ECDFs pooled over the 42 training videos (first per scene);
region-level references per scene (cd_feats, scene = Dxxx).  Nothing here looks at test labels."""
import importlib.util, json, os, subprocess, sys
import numpy as np
V = "/home/user/vad"; NW = f"{V}/nwpu"; H = os.path.expanduser("~")
spec = importlib.util.spec_from_file_location("vf", f"{H}/v4final.py"); vf = importlib.util.module_from_spec(spec)
_o = sys.stdout; sys.stdout = open(os.devnull, "w"); spec.loader.exec_module(vf); sys.stdout = _o
v4 = vf.v4
import glob
# The four long 1080p test videos were coded in 512-frame segments (nw_seg.py); their full grids do not fit in RAM,
# so per-frame statistics are computed per segment and concatenated (all statistics are per frame).
_fs0 = v4.frame_stats
def _fs(path):
    tag = os.path.basename(path)[:-4]; segs = sorted(glob.glob(f"{NW}/feat/seg/{tag}_*.npz"))
    if not segs or "/test/" not in path: return _fs0(path)
    P = [_fs0(f) for f in segs]; return {k: np.concatenate([q[k] for q in P]) for k in P[0]}
v4.frame_stats = _fs
names = [n for n in open(f"{NW}/sample.txt").read().split()
         if glob.glob(f"{NW}/feat/train/{n.split('_')[0]}_*.npz")]  # scenes with a normal training video (D094 has none)
J = {n: json.load(open(f"{NW}/vlm/{n}.json")) for n in names}
J1 = {n: json.load(open(f"{NW}/vlm1x/{n}.json")) for n in names}
GT = np.load(f"{NW}/data/groundtruth/NWPU_Campus_gt.npz")
order = [(n, min(J[n]["frames"], J1[n]["frames"], len(GT[n]))) for n in names]
te, teclip = v4.collect(f"{NW}/feat/test", order)
tr, trclip = v4.collect(f"{NW}/feat/train")
p, p1, lab, idx = [], [], [], []
for ci, (n, T) in enumerate(order):
    rows = np.where(teclip == ci)[0]; m = min(len(rows), T)
    idx += list(rows[:m]); p += J[n]["scores"][:m]; p1 += J1[n]["scores"][:m]; lab += list(GT[n][:m].astype(int))
idx = np.array(idx); te = {k: v[idx] for k, v in te.items()}; clip = teclip[idx]
p, p1, lab = np.array(p, float), np.array(p1, float), np.array(lab, int)
miss = [n for n, _ in order if not os.path.exists(f"{NW}/feat/test/{n}.npz")]
print("NWPU (scenes with training video): %d videos, %d frames (%.1f%% anomalous), unparsed 2x %d 1x %d; train %d videos; missing codec %s" % (
    len(np.unique(clip)), len(lab), 100 * lab.mean(), sum(J[n]["unparsed"] for n in names),
    sum(J1[n]["unparsed"] for n in names), len(np.unique(trclip)), miss), flush=True)
cov, z = vf.prep(tr, trclip, te, clip)
cm = v4.causal_mean; b = {k: cm(v, clip, 7) for k, v in z.items()}
# region-level evidence: cd_feats with an NWPU branch (scene = Dxxx), same order/frame counts
src = open(f"{V}/cd_feats.py").read()
br = ('elif ds == "nw":\n'
      '    order = [(n, T) for n, T in json.load(open("/home/user/vad/nwpu/nw_order.json"))]; TE, TR = "/home/user/vad/nwpu/feat/test", "/home/user/vad/nwpu/feat/train"\n'
      '    sc_te = sc_tr = (lambda t: t.split("_")[0])\n'
      'else:\n    names = sorted(f[:-5] for f in os.listdir(f"{V}/av/vlm")')
a = 'else:\n    names = sorted(f[:-5] for f in os.listdir(f"{V}/av/vlm")'
seg_load = ('_load0 = load\n'
            'def load(path, n=None):\n'
            '    segs = sorted(glob.glob("/home/user/vad/nwpu/feat/seg/%s_*.npz" % os.path.basename(path)[:-4]))\n'
            '    if not segs or "/test/" not in path: return _load0(path, n)\n'
            '    out, left = [], n\n'
            '    for f in segs:\n'
            '        if left is not None and left <= 0: break\n'
            '        o = _load0(f, left); out.append(o); left = None if left is None else left - len(o[2])\n'
            '    return tuple(np.concatenate([o[j] for o in out]) for j in range(3))\n'
            'def ref(frames):\n')
assert src.count(a) == 1 and src.count("def ref(frames):\n") == 1
one = ('    L = [load(f) for f in fs]\n'
       '    if len(L) == 1:  # one training video: cross-fit on its two temporal halves\n'
       '        T2 = len(L[0][2]) // 2; L = [tuple(x[:T2] for x in L[0]), tuple(x[T2:] for x in L[0])]\n')
assert src.count('    L = [load(f) for f in fs]\n') == 1
open(f"{NW}/cd_feats_nw.py", "w").write(src.replace(a, br).replace("def ref(frames):\n", seg_load).replace('    L = [load(f) for f in fs]\n', one))
json.dump(order, open(f"{NW}/nw_order.json", "w"))
subprocess.run(["python3", f"{NW}/cd_feats_nw.py", "nw"], check=True)
F = np.load(f"{V}/cdf/nw.npz"); assert len(F["m"]) == len(lab), (len(F["m"]), len(lab))
ef, ea = v4.ecdf_fit, v4.ecdf_apply
mb = cm(ea(ef(F["m_tr"]), F["m"]), clip, 7); eb = cm(ea(ef(F["e_tr"]), F["e"]), clip, 7)
np.savez(f"{V}/cdf/nl_nw.npz", lab=lab, clip=clip, p=p, p1=p1, has1=np.ones(len(p), bool), intra=F["intra"],
         s95=b["s95"], r=b["r"], mb=mb, eb=eb, cov=cov)
print("NL FEATS nw", len(lab), flush=True)
gd = f"{NW}/vlm_gemma"
if all(os.path.exists(f"{gd}/{n}.json") for n in names):
    G = {n: json.load(open(f"{gd}/{n}.json")) for n in names}; g = []
    for ci, (n, T) in enumerate(order):
        m = int((clip == ci).sum()); assert G[n]["frames"] >= m, n; g += G[n]["scores"][:m]
    np.savez(f"{V}/cdf/gem_nw.npz", p=np.array(g, float), lab=lab); print("GEM 2x saved", flush=True)
print("NW BUILD DONE", flush=True)
