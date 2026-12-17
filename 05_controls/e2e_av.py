#!/usr/bin/env python3
"""End-to-end wall-clock on CUHK Avenue test (21 videos, 15324 frames, 640x360), one machine (4-core AMD EPYC VPS),
sequential VLM requests (batch 1, concurrency 1) to the Qwen3-VL endpoint.  Camera encoding is not charged; frames are
streamed from the source video and only JPEG encoding + request are timed on the VLM side.
  CoDEF:     instrumented HM decode (CU metadata export) + grids + region scoring, then VLM at 2x on the called frames.
  Reference: HEVC decode to pixels (ffmpeg, 1 thread) + VLM at 1x on every frame.  Key read at run time, never printed."""
import base64, glob, io, json, os, shutil, subprocess, tempfile, time
import numpy as np
from PIL import Image
V = "/home/user/vad"
src = open(f"{V}/paper19.py").read(); exec(src[:src.index("PART = ")]); load_ds = load
rcc = s1x.scorer(); tmpl = rcc.PROMPTS["ped2"]
HM = f"{V}/codes/HM/bin/TAppDecoderStatic"; GRIDS = f"{V}/codes/01_extract/clip_grids3.py"
X265 = "keyint=32:min-keyint=32:qp=27:scenecut=0"
cdf = open(f"{V}/cd_feats.py").read(); cdf = cdf[cdf.index("def pool"):cdf.index("trf = sorted")]
K, NREF, TOPK = 4, 1500, 3; rng = np.random.default_rng(0); exec(cdf)
names = sorted(f[:-5] for f in os.listdir(f"{V}/av/vlm") if f.endswith(".json"))
counts = [json.load(open(f"{V}/av/vlm/{n}.json"))["frames"] for n in names]
z = load_ds("av"); lab, clip, it, eb = z["lab"], z["clip"], z["it"], z["eb"]; assert sum(counts) == len(lab)
call = sched_old(clip, it, (z["r"] + eb) / 2, TAU)
L = [load(f) for f in sorted(glob.glob(f"{V}/av/feat/train/*.npz"))]
Rm = ref(np.concatenate([l[0][~l[2]] for l in L])); Re = ref(np.concatenate([l[1][~l[2]] for l in L]))
W, H = 640, 360
def frames(n, cnt):
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", f"{V}/data/avenue/testing_videos/{n}.avi", "-vsync", "passthrough",
                          "-vf", f"scale={W}:{H}", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    for _ in range(cnt):
        b = p.stdout.read(W * H * 3)
        if len(b) < W * H * 3: break
        yield np.frombuffer(b, np.uint8).reshape(H, W, 3)
    p.stdout.close(); p.wait()
def vlm(a, sc):
    im = Image.fromarray(a)
    if sc != 1.0: im = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, "JPEG", quality=85); rcc.call(base64.b64encode(b.getvalue()).decode(), None, max_tokens=400, tmpl=tmpl)
res = {"frames": len(lab), "calls": int(call.sum()), "hm_s": 0.0, "grids_score_s": 0.0, "pixel_decode_s": 0.0,
       "codef_vlm_s": 0.0, "ref_vlm_s": 0.0}
tmp = tempfile.mkdtemp(prefix="e2eav_", dir=V); off = 0
for n, cnt in zip(names, counts):
    d = f"{tmp}/{n}"; os.makedirs(d)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", f"{V}/data/avenue/testing_videos/{n}.avi", "-vsync", "passthrough",
                    "-frames:v", str(cnt), "-pix_fmt", "yuv420p", "-c:v", "libx265", "-x265-params", X265, f"{d}/clip.265"],
                   check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t = time.perf_counter()
    with open(f"{d}/hm.log", "w") as lg: subprocess.run([HM, "-b", "clip.265", "-o", "/dev/null"], cwd=d, check=True, stdout=lg, stderr=lg)
    res["hm_s"] += time.perf_counter() - t; t = time.perf_counter()
    subprocess.run(["python3", GRIDS, f"{d}/cu_decode_info.csv", f"{d}/hm.log", f"{d}/g.npz"], check=True, stdout=subprocess.DEVNULL)
    mm, ee, iti = load(f"{d}/g.npz"); score(mm, Rm); score(ee, Re); res["grids_score_s"] += time.perf_counter() - t
    t = time.perf_counter()
    subprocess.run(["ffmpeg", "-loglevel", "error", "-threads", "1", "-i", f"{d}/clip.265", "-f", "null", "-"], check=True)
    res["pixel_decode_s"] += time.perf_counter() - t
    cs = call[off:off + cnt]
    for j, a in enumerate(frames(n, cnt)):
        t = time.perf_counter(); vlm(a, 1.0); res["ref_vlm_s"] += time.perf_counter() - t
        if cs[j]:
            t = time.perf_counter(); vlm(a, 2.0); res["codef_vlm_s"] += time.perf_counter() - t
    off += cnt; shutil.rmtree(d, ignore_errors=True)
    c = res["hm_s"] + res["grids_score_s"] + res["codef_vlm_s"]; r = res["pixel_decode_s"] + res["ref_vlm_s"]
    res["speedup"] = r / c; res["done_videos"] = names.index(n) + 1; print(json.dumps(res), flush=True)
json.dump(res, open(f"{V}/e2e_av.json", "w"), indent=1); shutil.rmtree(tmp, ignore_errors=True); print("E2E_AV DONE", flush=True)
