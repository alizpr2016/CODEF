#!/usr/bin/env python3
"""NWPU Campus (test split) through the paper's current pipeline (held-out benchmark).
  python3 av_run.py codec  # x265 (paper params) -> instrumented HM -> clip_grids3; test (21) then train (16)
  python3 av_run.py vlm    # frozen PROMPTS['ped2'], 2x LANCZOS, JPEG q85, P(YES), every test frame
Frames are piped from ffmpeg in memory (no frame files on disk).  Resumable.  Stops above 80% disk."""
import concurrent.futures as cf, base64, io, json, os, shutil, subprocess, sys, tempfile, time, types
import numpy as np
H, V = "/home/user", "/home/user/vad"
SRC, OUT = f"{V}/nwpu/data/videos", f"{V}/nwpu"
HM = f"{V}/codes/HM/bin/TAppDecoderStatic"
GRIDS = f"{V}/codes/01_extract/clip_grids3.py"
X265 = "keyint=32:min-keyint=32:qp=27:scenecut=0"
SCALE, JPEGQ, CONC = 2.0, 85, 8
def disk_ok():
    u = int(subprocess.run(["df", "--output=pcent", "/"], capture_output=True, text=True).stdout.split()[-1].rstrip("%"))
    if u > 75: print("DISK GUARD: %d%% > 75%%, stopping" % u, flush=True)
    return u <= 75
def vids(split):
    d = f"{SRC}/{'Test' if split == 'test' else 'Train'}"
    if split == "test":
        S = open(f"{OUT}/sample.txt").read().split()
        for s in S:
            while not os.path.exists(f"{d}/{s}.avi"): time.sleep(60)
        return [(s, f"{d}/{s}.avi") for s in S]
    return [(os.path.splitext(f)[0], f"{d}/{f}") for f in sorted(os.listdir(d)) if f.endswith(".avi")]
def codec():
    for split in ("test",):
        out = f"{OUT}/feat/{split}"; os.makedirs(out, exist_ok=True); n = 0
        for v, src in vids(split):
            dst = f"{out}/{v}.npz"
            if os.path.exists(dst) and os.path.getsize(dst) > 0: continue
            if not disk_ok(): return
            d = tempfile.mkdtemp(prefix="nwc_", dir=f"{OUT}/tmp")
            try:
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vsync", "passthrough",
                                "-pix_fmt", "yuv420p", "-c:v", "libx265", "-x265-params", X265, f"{d}/clip.265"],
                               check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                with open(f"{d}/hm.log", "w") as lg:
                    subprocess.run([HM, "-b", "clip.265", "-o", "/dev/null"], cwd=d, check=True, stdout=lg, stderr=lg)
                subprocess.run(["python3", GRIDS, f"{d}/cu_decode_info.csv", f"{d}/hm.log", dst], check=True, stdout=subprocess.DEVNULL)
                n += 1; print("  codec %s %s" % (split, v), flush=True)
            except Exception as e:
                print("  codec FAIL", split, v, type(e).__name__, str(e)[:100], flush=True)
            finally:
                shutil.rmtree(d, ignore_errors=True)
        print("CODEC %s DONE (%d new)" % (split, n), flush=True)
    print("CODEC ALL DONE", flush=True)
def frames(src):
    w, h = map(int, subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height",
                                    "-of", "csv=p=0", src], capture_output=True, text=True).stdout.strip().split(","))
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", src, "-vsync", "passthrough", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
def vlm():
    e = {}
    for line in open(f"{H}/bench/codes/.env"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, val = line.split("=", 1); e[k.strip()] = val.strip().strip('"')
    env = {"VLM_URL": e["PILOT_A_API_BASE_URL"].rstrip("/") + "/chat/completions",
           "VLM_API_KEY": e["PILOT_A_API_KEY"], "VLM_MODEL": e["PILOT_A_API_MODEL"]}
    assert env["VLM_MODEL"] == "qwen3vl-30b", "unexpected model"
    src = open(f"{V}/codes/02_vlm/run_cue_conditions.py").read()
    assert src.count("ENV = load_env()") == 1
    rcc = types.ModuleType("rcc"); rcc.__dict__["__ENV__"] = env
    exec(compile(src.replace("ENV = load_env()", "ENV = __ENV__"), "run_cue_conditions.py", "exec"), rcc.__dict__)
    print("scorer model", rcc.MODEL, flush=True)
    from PIL import Image
    tmpl = rcc.PROMPTS["ped2"]; out = f"{OUT}/vlm"; os.makedirs(out, exist_ok=True)
    t0, tot = time.time(), 0
    for v, src in vids("test"):
        dst = f"{out}/{v}.json"
        if os.path.exists(dst): continue
        fr = frames(src)
        def one(a):
            im = Image.fromarray(a)
            im = im.resize((int(im.width * SCALE), int(im.height * SCALE)), Image.LANCZOS)
            b = io.BytesIO(); im.save(b, "JPEG", quality=JPEGQ)
            p, _ = rcc.call(base64.b64encode(b.getvalue()).decode(), None, max_tokens=400, tmpl=tmpl)
            return p
        with cf.ThreadPoolExecutor(CONC) as ex: sc = list(ex.map(one, fr))
        bad = sum(s is None for s in sc)
        json.dump({"video": v, "frames": len(fr), "unparsed": bad, "scores": [0.5 if s is None else s for s in sc]}, open(dst, "w"))
        tot += len(fr); el = time.time() - t0
        print("  vlm %s %d fr unparsed %d  %.2f fr/s  %.0f min" % (v, len(fr), bad, tot / el, el / 60), flush=True)
    print("VLM ALL DONE", flush=True)
if __name__ == "__main__":
    os.makedirs(f"{OUT}/tmp", exist_ok=True)
    {"codec": codec, "vlm": vlm}[sys.argv[1]]()
