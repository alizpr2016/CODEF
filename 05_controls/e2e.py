#!/usr/bin/env python3
"""End-to-end wall-clock on UCSD Ped2 test (12 clips, 2010 frames), single machine, sequential VLM requests (concurrency 1)
and, separately, 8 concurrent requests.  Encoding is the camera's and is not charged.
  CoDEF:     instrumented HEVC decode (HM, CU metadata) + grids + frame/region evidence + trigger
             + VLM on the called frames at 2x (resize + JPEG + request).
  Reference: HEVC decode to pixels (ffmpeg) + VLM on every frame at 1x (JPEG + request).
Fusion arithmetic is negligible and not timed separately.  Key read at run time, never printed."""
import base64, glob, io, json, os, shutil, subprocess, sys, tempfile, time, concurrent.futures as cf
import numpy as np
from PIL import Image
V = "/home/user/vad"
src = open(f"{V}/paper19.py").read(); exec(src[:src.index("PART = ")]); load_ds = load
rcc = s1x.scorer(); tmpl = rcc.PROMPTS["ped2"]
HM = f"{V}/codes/HM/bin/TAppDecoderStatic"; GRIDS = f"{V}/codes/01_extract/clip_grids3.py"
X265 = "keyint=32:min-keyint=32:qp=27:scenecut=0"
cdf = open(f"{V}/cd_feats.py").read(); cdf = cdf[cdf.index("def pool"):cdf.index("trf = sorted")]
K, NREF, TOPK = 4, 1500, 3; rng = np.random.default_rng(0); exec(cdf)
segs = sorted(json.load(open(f"{V}/h/qpsweep/qp27/segments.json")), key=lambda s: s["clip_index"])
z = load_ds("ped2"); lab, clip, it, eb = z["lab"], z["clip"], z["it"], z["eb"]
call = sched_old(clip, it, (z["r"] + eb) / 2, TAU)
# per-block references (offline calibration, not timed)
trf = sorted(glob.glob(f"{V}/h/ds/v4/ped2_train/*.npz")); L = [load(f) for f in trf]
Rm = ref(np.concatenate([l[0][~l[2]] for l in L])); Re = ref(np.concatenate([l[1][~l[2]] for l in L]))
tmp = tempfile.mkdtemp(prefix="e2e_", dir=V); files, streams = [], []
for s in segs:
    fs = sorted(glob.glob(f"{V}/data/ped2/Test/{s['clip']}/*.tif"))[:s["count"]]; files += fs
    d = f"{tmp}/{s['clip']}"; os.makedirs(d)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "10", "-pattern_type", "glob", "-i",
                    f"{V}/data/ped2/Test/{s['clip']}/*.tif", "-frames:v", str(s["count"]), "-pix_fmt", "yuv420p",
                    "-c:v", "libx265", "-x265-params", X265, f"{d}/clip.265"], check=True, stdin=subprocess.DEVNULL,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    streams.append(d)
assert len(files) == len(lab), (len(files), len(lab))
def enc(f, sc):
    im = Image.open(f).convert("RGB")
    if sc != 1.0: im = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, "JPEG", quality=85); return base64.b64encode(b.getvalue()).decode()
def vlm(f, sc): rcc.call(enc(f, sc), None, max_tokens=400, tmpl=tmpl)
res = {}
t = time.perf_counter()
for d in streams:
    with open(f"{d}/hm.log", "w") as lg: subprocess.run([HM, "-b", "clip.265", "-o", "/dev/null"], cwd=d, check=True, stdout=lg, stderr=lg)
    subprocess.run(["python3", GRIDS, f"{d}/cu_decode_info.csv", f"{d}/hm.log", f"{d}/g.npz"], check=True, stdout=subprocess.DEVNULL)
    mm, ee, iti = load(f"{d}/g.npz"); score(mm, Rm); score(ee, Re)
res["codec_branch_s"] = time.perf_counter() - t
t = time.perf_counter()
for d in streams: subprocess.run(["ffmpeg", "-loglevel", "error", "-threads", "1", "-i", f"{d}/clip.265", "-f", "null", "-"], check=True)
res["pixel_decode_s"] = time.perf_counter() - t
idx = np.where(call)[0]; res["calls"] = int(len(idx)); res["frames"] = len(files)
for conc in (1, 8):
    t = time.perf_counter()
    with cf.ThreadPoolExecutor(conc) as ex: list(ex.map(lambda i: vlm(files[i], 2.0), idx))
    res["codef_vlm_s_conc%d" % conc] = time.perf_counter() - t
    t = time.perf_counter()
    with cf.ThreadPoolExecutor(conc) as ex: list(ex.map(lambda f: vlm(f, 1.0), files))
    res["ref_vlm_s_conc%d" % conc] = time.perf_counter() - t
    c = res["codec_branch_s"] + res["codef_vlm_s_conc%d" % conc]; r = res["pixel_decode_s"] + res["ref_vlm_s_conc%d" % conc]
    res["speedup_conc%d" % conc] = r / c
    print(json.dumps(res), flush=True)
json.dump(res, open(f"{V}/e2e_ped2.json", "w"), indent=1)
shutil.rmtree(tmp, ignore_errors=True); print("E2E DONE", flush=True)
