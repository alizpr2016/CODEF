#!/usr/bin/env python3
"""Cost of the VLM at 1x vs 2x, measured on the same frames, interleaved so that shared-endpoint load
affects both equally.  Per dataset 48 frames; 6 rounds; in each round one batch of 8 frames is scored at
1x and at 2x (order alternates) with 8 concurrent requests, as in the production runs.  Also single-request
latency (concurrency 1) on 8 frames per scale.  Client-side resize+JPEG time is measured separately."""
import base64, io, json, os, shutil, subprocess, sys, tempfile, time
import concurrent.futures as cf
sys.path.insert(0, "/home/user/vad")
import importlib.util
sp = importlib.util.spec_from_file_location("s1x", "/home/user/vad/s1x.py"); s1x = importlib.util.module_from_spec(sp); sp.loader.exec_module(s1x)
from PIL import Image
V = "/home/user/vad"; rcc = s1x.scorer(); tmpl = rcc.PROMPTS["ped2"]
tmp = tempfile.mkdtemp(prefix="tm1x_", dir=V)


def ped2():
    d = f"{V}/data/ped2/Test/Test001"; n = sorted(x for x in os.listdir(d) if x.endswith(".tif")); return [f"{d}/{x}" for x in n[::3][:48]]


def vid(src, tag):
    o = f"{tmp}/{tag}"; os.makedirs(o, exist_ok=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-i", src, "-vf", "select=not(mod(n\\,6))", "-vsync", "vfr",
                    "-frames:v", "48", f"{o}/%03d.png"], check=True, stdin=subprocess.DEVNULL)
    return [f"{o}/{x}" for x in sorted(os.listdir(o))]


def avenue(): return vid(f"{V}/data/avenue/testing_videos/01.avi", "av")


def sh():
    d = f"{V}/sh1x/frames/01_0014"; n = sorted(x for x in os.listdir(d) if x.endswith(".jpg")); return [f"{d}/{x}" for x in n[::5][:48]]


def ub():
    sp2 = importlib.util.spec_from_file_location("ubr", f"{V}/ub_run.py"); ubr = importlib.util.module_from_spec(sp2); sp2.loader.exec_module(ubr)
    v = ubr.names("test")[0]; d = f"{tmp}/ubsrc"; os.makedirs(d, exist_ok=True)
    src = ubr.fetch(ubr.open_zip(), v, d); return vid(src, "ub")


def enc(f, scale):
    t = time.perf_counter(); im = Image.open(f).convert("RGB")
    if scale != 1.0: im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, "JPEG", quality=85); s = base64.b64encode(b.getvalue()).decode()
    return s, time.perf_counter() - t, im.size


def call(b64):
    p, _ = rcc.call(b64, None, max_tokens=400, tmpl=tmpl); return p


res = {}
for name, fn in [("ped2", ped2), ("av", avenue), ("sh", sh), ("ub", ub)]:
    files = fn(); assert len(files) >= 48, (name, len(files))
    E = {}
    for sc in (1.0, 2.0):
        e = [enc(f, sc) for f in files[:48]]; E[sc] = [x[0] for x in e]
        res.setdefault(name, {})["encode_ms_%gx" % sc] = 1000 * sum(x[1] for x in e) / 48
        res[name]["size_%gx" % sc] = e[0][2]
    wall = {1.0: 0.0, 2.0: 0.0}
    with cf.ThreadPoolExecutor(8) as ex:
        for r in range(6):
            for sc in ((1.0, 2.0) if r % 2 == 0 else (2.0, 1.0)):
                t = time.perf_counter(); list(ex.map(call, E[sc][8 * r: 8 * r + 8])); wall[sc] += time.perf_counter() - t
    lat = {1.0: [], 2.0: []}
    for i in range(8):
        for sc in ((1.0, 2.0) if i % 2 == 0 else (2.0, 1.0)):
            t = time.perf_counter(); call(E[sc][i]); lat[sc].append(time.perf_counter() - t)
    for sc in (1.0, 2.0):
        res[name]["vlm_ms_per_frame_conc8_%gx" % sc] = 1000 * wall[sc] / 48
        res[name]["latency_ms_conc1_%gx" % sc] = 1000 * sorted(lat[sc])[4]
    print(name, json.dumps(res[name]), flush=True)
json.dump(res, open(f"{V}/tm1x.json", "w"), indent=1)
shutil.rmtree(tmp, ignore_errors=True)
print("TM1X DONE", flush=True)
