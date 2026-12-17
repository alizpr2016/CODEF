#!/usr/bin/env python3
"""NWPU Campus cost components, same protocol as tm1x.py: single-request VLM latency (median of 8, 1x and 2x
interleaved on the same frames) + client resize/JPEG time; HEVC full decode and HM parse time per frame."""
import base64, io, json, os, re, shutil, subprocess, sys, tempfile, time
import importlib.util
sp = importlib.util.spec_from_file_location("s1x", "/home/user/vad/s1x.py"); s1x = importlib.util.module_from_spec(sp); sp.loader.exec_module(s1x)
from PIL import Image
V = "/home/user/vad"; rcc = s1x.scorer(); tmpl = rcc.PROMPTS["ped2"]
tmp = tempfile.mkdtemp(prefix="tmnw_", dir=V); res = {}
src = f"{V}/nwpu/data/videos/Test/D001_01.avi"
subprocess.run(["ffmpeg", "-loglevel", "error", "-i", src, "-vf", "select=not(mod(n\\,6))", "-vsync", "vfr",
                "-frames:v", "8", f"{tmp}/%03d.png"], check=True, stdin=subprocess.DEVNULL)
files = [f"{tmp}/{x}" for x in sorted(os.listdir(tmp)) if x.endswith(".png")]
def enc(f, sc):
    t = time.perf_counter(); im = Image.open(f).convert("RGB")
    if sc != 1.0: im = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, "JPEG", quality=85); s = base64.b64encode(b.getvalue()).decode()
    return s, time.perf_counter() - t, im.size
E = {}
for sc in (1.0, 2.0):
    e = [enc(f, sc) for f in files]; E[sc] = [x[0] for x in e]
    res["encode_ms_%gx" % sc] = 1000 * sum(x[1] for x in e) / len(e); res["size_%gx" % sc] = e[0][2]
lat = {1.0: [], 2.0: []}
for i in range(8):
    for sc in ((1.0, 2.0) if i % 2 == 0 else (2.0, 1.0)):
        t = time.perf_counter(); rcc.call(E[sc][i], None, max_tokens=400, tmpl=tmpl); lat[sc].append(time.perf_counter() - t)
for sc in (1.0, 2.0): res["latency_ms_conc1_%gx" % sc] = 1000 * sorted(lat[sc])[4]
bs = f"{V}/nwpu/tmp/nws_y3gcdi83/clip.265"
n = int(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames",
                        "-of", "csv=p=0", bs], capture_output=True, text=True).stdout.strip())
t = time.perf_counter(); subprocess.run(["ffmpeg", "-loglevel", "error", "-threads", "1", "-i", bs, "-f", "null", "-"], check=True); dec = time.perf_counter() - t
res["frames"] = n; res["decode_ms_per_frame_1thread"] = 1000 * dec / n
hl = open(f"{V}/nwpu/tmp/nws_y3gcdi83/hm.log").read(); m = re.findall(r"Total Time:\s*([\d.]+)", hl)
res["hm_parse_ms_per_frame"] = 1000 * float(m[-1]) / n if m else None
json.dump(res, open(f"{V}/tmnw.json", "w"), indent=1); print(json.dumps(res), flush=True)
shutil.rmtree(tmp, ignore_errors=True); print("TMNW DONE", flush=True)
