"""Time full vs parse-only decoding of the instrumented HM decoder on the paper's
streams (same x265 settings), 12 clips per dataset, and check the CSVs match.
One binary, two modes (HM_PARSE_ONLY unset / set); no reconstructed output is
written in either mode.  Each clip is decoded 3 times per mode; the minimum is kept."""
import csv, glob, hashlib, json, os, shutil, subprocess, sys, tempfile, time
sys.path.insert(0, "/home/user/vad")
H = "/home/user"; V = f"{H}/vad"
NEW = f"{V}/hm_parse/bin/umake/gcc-9.4/x86_64/release/TAppDecoder"
ORIG = f"{V}/codes/HM/bin/TAppDecoderStatic"
GRIDS = f"{V}/codes/01_extract/clip_grids3.py"
X265 = "keyint=32:min-keyint=32:qp=27:scenecut=0"
T = tempfile.mkdtemp(prefix="pt_", dir=f"{V}/av/tmp")


def enc(inp, out, glob_in):
    a = ["ffmpeg", "-y", "-loglevel", "error"] + (["-pattern_type", "glob"] if glob_in else []) + [
        "-i", inp, "-vf", "setpts=N/(30*TB)", "-r", "30", "-vsync", "cfr", "-pix_fmt", "yuv420p",
        "-c:v", "libx265", "-x265-params", X265, out]
    subprocess.run(a, check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def dec(binary, stream, d, parse):
    env = dict(os.environ)
    env.pop("HM_PARSE_ONLY", None)
    if parse:
        env["HM_PARSE_ONLY"] = "1"
    for f in ("cu_decode_info.csv", "hm.log"):
        if os.path.exists(f"{d}/{f}"):
            os.remove(f"{d}/{f}")
    t = time.perf_counter()
    with open(f"{d}/hm.log", "w") as lg:
        subprocess.run([binary, "-b", stream], cwd=d, check=True, stdout=lg, stderr=lg, env=env)
    return time.perf_counter() - t


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


clips = []
AVD = f"{V}/data/avenue/testing_videos"
for f in sorted(os.listdir(AVD))[:12]:
    clips.append(("Avenue", os.path.splitext(f)[0], f"{AVD}/{f}", False))


def enc(inp, out, glob_in):   # identical to av_run.py
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", inp, "-vsync", "passthrough",
                    "-pix_fmt", "yuv420p", "-c:v", "libx265", "-x265-params", X265, out],
                   check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


import importlib.util, numpy as np
spec = importlib.util.spec_from_file_location("v4", f"{V}/codes/03_protocol/v4eval.py")
v4 = importlib.util.module_from_spec(spec); _o = sys.stdout; sys.stdout = open(os.devnull, "w"); spec.loader.exec_module(v4); sys.stdout = _o


def run(stream, d, parse=False, stats=False, csv_out=True, reps=3):
    env = dict(os.environ)
    for k in ("HM_PARSE_ONLY", "HM_STATS", "HM_NO_CSV"):
        env.pop(k, None)
    if parse: env["HM_PARSE_ONLY"] = "1"
    if stats: env["HM_STATS"] = "1"
    if not csv_out: env["HM_NO_CSV"] = "1"
    best = 1e9
    for _ in range(reps):
        for f in ("cu_decode_info.csv", "frame_stats.csv"):
            if os.path.exists(f"{d}/{f}"): os.remove(f"{d}/{f}")
        t = time.perf_counter()
        with open(f"{d}/hm.log", "w") as lg:
            subprocess.run([NEW, "-b", stream], cwd=d, check=True, stdout=lg, stderr=lg, env=env)
        best = min(best, time.perf_counter() - t)
    return best


rows = []
for ds, name, inp, g in clips:
    d = f"{T}/{ds}_{name}"; os.makedirs(d, exist_ok=True)
    enc(inp, f"{d}/clip.265", g)
    tA = run("clip.265", d)                                   # paper path: full decode + CSV
    t = time.perf_counter()
    subprocess.run(["python3", GRIDS, f"{d}/cu_decode_info.csv", f"{d}/hm.log", f"{d}/g.npz"], check=True, stdout=subprocess.DEVNULL)
    py = v4.frame_stats(f"{d}/g.npz")
    tR = time.perf_counter() - t                              # CSV -> two scalars in Python
    F = len(py["s95"])
    tB = run("clip.265", d, parse=True)                       # parse-only + CSV
    tC = run("clip.265", d, stats=True, csv_out=False)        # full decode, stats in decoder
    tD = run("clip.265", d, parse=True, stats=True, csv_out=False)   # parse-only, stats in decoder
    cs = list(csv.DictReader(open(f"{d}/frame_stats.csv")))
    c = {k: np.array([float(r[k]) for r in cs]) for k in ("s95", "s95_raw", "r", "intra_pic")}
    ok = len(cs) == F
    ds95 = np.abs(c["s95"] - py["s95"]).max() if ok else float("nan")
    dr = (np.abs(c["r"] - py["r"]) / np.maximum(np.abs(py["r"]), 1e-9)).max() if ok else float("nan")
    din = int((c["intra_pic"] != py["intra_pic"]).sum()) if ok else -1
    rows.append((ds, F, tA, tR, tB, tC, tD, ds95, dr, din))
    print("%-12s %-30s %4d fr | paper %.2f+%.2f | parse+csv %.2f | full+stats %.2f | parse+stats %.2f ms/fr | max|ds95| %.2g  max rel dr %.2g  intra diff %d" % (
        ds, name, F, 1e3 * tA / F, 1e3 * tR / F, 1e3 * tB / F, 1e3 * tC / F, 1e3 * tD / F, ds95, dr, din), flush=True)
    shutil.rmtree(d, ignore_errors=True)

print("\nsummary, ms per frame (frame-weighted); paper path = full decode + CSV + Python reduction")
for ds in ("Avenue",):
    r = [x for x in rows if x[0] == ds]; F = sum(x[1] for x in r)
    s = lambda i: 1e3 * sum(x[i] for x in r) / F
    print("  %-12s %5d fr | decode %.2f + python %.2f = %.2f | parse+csv %.2f | full+stats %.2f | parse+stats %.2f | speed-up %.1fx | max|ds95| %.2g  max rel dr %.2g  intra diffs %d" % (
        ds, F, s(2), s(3), s(2) + s(3), s(4), s(5), s(6), (s(2) + s(3)) / s(6),
        max(x[7] for x in r), max(x[8] for x in r), sum(x[9] for x in r)))
shutil.rmtree(T, ignore_errors=True)
