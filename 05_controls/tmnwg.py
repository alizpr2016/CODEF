#!/usr/bin/env python3
"""Gemma-4 single-request latency on NWPU Campus at 1x and 2x, same protocol as tm1g.py / tmnw.py
(8 frames, interleaved, concurrency 1, median).  Key read at run time, never printed."""
import base64, io, json, os, shutil, subprocess, tempfile, time
from PIL import Image
V = "/home/user/vad"
g = open(f"{V}/gem1x.py").read(); g = g[:g.index("def score_images")]
G = {}; exec(compile(g, "gem1x_head", "exec"), G); rcc = G["scorer"](); tmpl = rcc.PROMPTS["ped2"]
tmp = tempfile.mkdtemp(prefix="tmnwg_", dir=V)
subprocess.run(["ffmpeg", "-loglevel", "error", "-i", f"{V}/nwpu/data/videos/Test/D001_01.avi", "-vf", "select=not(mod(n\\,6))",
                "-vsync", "vfr", "-frames:v", "8", f"{tmp}/%03d.png"], check=True, stdin=subprocess.DEVNULL)
files = [f"{tmp}/{x}" for x in sorted(os.listdir(tmp))]
def enc(f, sc):
    im = Image.open(f).convert("RGB")
    if sc != 1.0: im = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, "JPEG", quality=85); return base64.b64encode(b.getvalue()).decode()
E = {sc: [enc(f, sc) for f in files] for sc in (1.0, 2.0)}
lat = {1.0: [], 2.0: []}
for i in range(8):
    for sc in ((1.0, 2.0) if i % 2 == 0 else (2.0, 1.0)):
        t0 = time.perf_counter(); rcc.call(E[sc][i], None, max_tokens=400, tmpl=tmpl); lat[sc].append(time.perf_counter() - t0)
res = {"latency_ms_conc1_%gx" % sc: 1000 * sorted(lat[sc])[4] for sc in (1.0, 2.0)}
json.dump(res, open(f"{V}/tmnwg.json", "w"), indent=1); print(json.dumps(res), flush=True)
shutil.rmtree(tmp, ignore_errors=True); print("TMNWG DONE", flush=True)
