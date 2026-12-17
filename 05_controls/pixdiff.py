#!/usr/bin/env python3
"""Pixel-domain control signal: mean absolute luma difference between consecutive frames (frames downscaled to
width 160), per test frame, aligned to the order of cdf/nl_{ds}.npz.  First frame of a clip = 0.  usage: pixdiff.py ds..."""
import glob, json, os, subprocess, sys, numpy as np
from PIL import Image
V = "/home/user/vad"; W = 160
def from_files(files):
    out, prev = [], None
    for f in files:
        im = Image.open(f).convert("L"); im = im.resize((W, max(1, round(im.height * W / im.width))), Image.BILINEAR)
        x = np.asarray(im, np.float32); out.append(0.0 if prev is None else float(np.abs(x - prev).mean())); prev = x
    return out
def from_video(src, n):
    p = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", src, "-vf", f"scale={W}:-2", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
                       capture_output=True, check=True)
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0",
                            src], capture_output=True, text=True).stdout.strip().split(",")
    h = int(round(int(probe[1]) * W / int(probe[0]) / 2) * 2)
    a = np.frombuffer(p.stdout, np.uint8); T = len(a) // (W * h); a = a[:T * W * h].reshape(T, h, W).astype(np.float32)
    d = np.r_[0.0, np.abs(np.diff(a, axis=0)).mean(axis=(1, 2))]
    return list(d[:n]) + [float(d[-1])] * max(0, n - len(d))
for ds in sys.argv[1:]:
    z = np.load(f"{V}/cdf/nl_{ds}.npz"); N = len(z["lab"]); sig = []
    if ds == "ped2":
        for s in sorted(json.load(open(f"{V}/h/qpsweep/qp27/segments.json")), key=lambda s: s["clip_index"]):
            fs = sorted(glob.glob(f"{V}/data/ped2/Test/{s['clip']}/*.tif"))[:s["count"]]; sig += from_files(fs)
    elif ds == "sh":
        for s in sorted(json.load(open(f"{V}/h/ds/shtech_official/segments.json")), key=lambda s: s["clip_index"]):
            fs = sorted(glob.glob(f"{s['source_path']}/*.jpg"))[:s["count"]]; sig += from_files(fs)
    elif ds == "av":
        for n in sorted(f[:-5] for f in os.listdir(f"{V}/av/vlm") if f.endswith(".json")):
            sig += from_video(f"{V}/data/avenue/testing_videos/{n}.avi", json.load(open(f"{V}/av/vlm/{n}.json"))["frames"])
    elif ds == "nw":
        for n, T in json.load(open(f"{V}/nwpu/nw_order.json")):
            sig += from_video(f"{V}/nwpu/data/videos/Test/{n}.avi", T)
    sig = np.asarray(sig, np.float32); print(ds, "frames", len(sig), "expected", N, flush=True)
    assert len(sig) == N, (ds, len(sig), N)
    np.save(f"{V}/cdf/pix_{ds}.npy", sig)
print("PIXDIFF DONE", flush=True)
