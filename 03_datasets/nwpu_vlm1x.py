#!/usr/bin/env python3
"""NWPU Campus test split, frozen VLM scorer exactly as av_run.py / av_run_gemma.py:
PROMPTS['ped2'], 2x LANCZOS, JPEG q85, P(YES), every test frame.  Frames are streamed from
ffmpeg in batches of 64 (1080p videos do not fit in RAM whole).  Resumable per video.
  python3 nwpu_vlm.py qwen|gemma"""
import concurrent.futures as cf, base64, io, json, os, subprocess, sys, time, types
import numpy as np
from PIL import Image
V = "/home/user/vad"; SRC = f"{V}/nwpu/data/videos/Test"
SCALE, JPEGQ, CONC, BATCH = 1.0, 85, 8, 16
which = sys.argv[1]
if which == "qwen":
    e = {}
    for line in open("/home/user/bench/codes/.env"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, val = line.split("=", 1); e[k.strip()] = val.strip().strip('"')
    env = {"VLM_URL": e["PILOT_A_API_BASE_URL"].rstrip("/") + "/chat/completions",
           "VLM_API_KEY": e["PILOT_A_API_KEY"], "VLM_MODEL": e["PILOT_A_API_MODEL"]}
    assert env["VLM_MODEL"] == "qwen3vl-30b", "unexpected model"; OUT = f"{V}/nwpu/vlm1x"
else:
    key = None
    for line in open(f"{V}/vlm2.env"):
        if line.strip().startswith("GEMMA_API_KEY="): key = line.strip().split("=", 1)[1].strip().strip('"')
    if not key.startswith("ah-"): key = "ah-" + key
    env = {"VLM_URL": os.environ["GEMMA_URL"], "VLM_API_KEY": key, "VLM_MODEL": "gemma-4-31B-it"}
    OUT = f"{V}/nwpu/vlm_gemma1x"
src = open(f"{V}/codes/02_vlm/run_cue_conditions.py").read()
assert src.count("ENV = load_env()") == 1
rcc = types.ModuleType("rcc"); rcc.__dict__["__ENV__"] = env
exec(compile(src.replace("ENV = load_env()", "ENV = __ENV__"), "run_cue_conditions.py", "exec"), rcc.__dict__)
print("scorer model", rcc.MODEL, flush=True)
tmpl = rcc.PROMPTS["ped2"]; os.makedirs(OUT, exist_ok=True)
def one(a):
    im = Image.fromarray(a)
    im = im.resize((int(im.width * SCALE), int(im.height * SCALE)), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, "JPEG", quality=JPEGQ)
    p, _ = rcc.call(base64.b64encode(b.getvalue()).decode(), None, max_tokens=400, tmpl=tmpl)
    return p
t0, tot = time.time(), 0
SAMPLE = open(f"{V}/nwpu/sample.txt").read().split()
for f in [s + ".avi" for s in SAMPLE]:
    while not os.path.exists(f"{SRC}/{f}"): time.sleep(60)
    v = f[:-4]; dst = f"{OUT}/{v}.json"
    if os.path.exists(dst): continue
    p = f"{SRC}/{f}"
    w, h = map(int, subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height",
                                    "-of", "csv=p=0", p], capture_output=True, text=True).stdout.strip().split(","))
    pr = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-i", p, "-vsync", "passthrough", "-f", "rawvideo",
                           "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
    sc, fsz = [], w * h * 3
    with cf.ThreadPoolExecutor(CONC) as ex:
        while True:
            raw = pr.stdout.read(fsz * BATCH)
            if not raw: break
            fr = np.frombuffer(raw[: len(raw) // fsz * fsz], np.uint8).reshape(-1, h, w, 3)
            sc += list(ex.map(one, fr))
    if pr.wait() != 0: print("  ffmpeg FAIL", v, flush=True); continue
    bad = sum(s is None for s in sc)
    json.dump({"video": v, "frames": len(sc), "unparsed": bad, "scores": [0.5 if s is None else s for s in sc]}, open(dst + ".tmp", "w"))
    os.replace(dst + ".tmp", dst)
    tot += len(sc); el = time.time() - t0
    print("  vlm %s %d fr unparsed %d  %.2f fr/s  %.0f min" % (v, len(sc), bad, tot / el, el / 60), flush=True)
print("VLM ALL DONE", flush=True)
