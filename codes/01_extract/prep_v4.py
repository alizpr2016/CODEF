#!/usr/bin/env python3
"""Codec grids for the v4 protocol: hierarchical-B primary encoding, and the
official normal training splits that the calibration ECDFs are fitted on.

v4 calibrates on training video rather than on test-time ranks, so the training
splits have to be extracted too -- 16 Ped2 clips and 330 ShanghaiTech clips.
The encoder is x265 at its medium defaults (four B pictures, adaptive B
selection, three references) with a fixed 32-picture intra period and scene-cut
detection disabled, which is the configuration under which reference-distance
normalisation is actually active.

Order is cheapest-first so the Ped2 rows can be filled while ShanghaiTech runs.
"""
import glob, json, os, shutil, subprocess, sys, tempfile, time
import numpy as np

H = os.path.expanduser("~")
HM = f"{H}/vad/codes/HM/bin/TAppDecoderStatic"
X265 = "keyint=32:min-keyint=32:qp=27:scenecut=0"


def encode_decode(src_glob, dst):
    d = tempfile.mkdtemp(prefix="v4_")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-pattern_type", "glob",
             "-i", src_glob, "-vf", "setpts=N/(30*TB)", "-r", "30",
             "-vsync", "cfr", "-pix_fmt", "yuv420p", "-c:v", "libx265",
             "-x265-params", X265, f"{d}/clip.265"],
            check=True, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with open(f"{d}/hm.log", "w") as lg:
            subprocess.run([HM, "-b", "clip.265", "-o", "/dev/null"],
                           cwd=d, check=True, stdout=lg, stderr=lg)
        subprocess.run(["python3", f"{H}/clip_grids3.py",
                        f"{d}/cu_decode_info.csv", f"{d}/hm.log", dst],
                       check=True)
        return True
    except subprocess.CalledProcessError:
        return False
    finally:
        shutil.rmtree(d, ignore_errors=True)


def job(name, items, outdir):
    """items: list of (tag, source directory)"""
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time(); done = 0; skipped = 0
    for tag, srcdir in items:
        dst = f"{outdir}/{tag}.npz"
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            skipped += 1
            continue
        ext = "jpg"
        if not glob.glob(f"{srcdir}/*.jpg"):
            ext = "tif" if glob.glob(f"{srcdir}/*.tif") else "png"
        ok = encode_decode(f"{srcdir}/*.{ext}", dst)
        done += ok
        if done % 10 == 0 and done:
            du = subprocess.run(["df", "-h", "/home/user"], capture_output=True,
                                text=True).stdout.strip().split("\n")[-1].split()[4]
            print("  [%s] %d/%d built, %.1f min, disk %s"
                  % (name, done, len(items) - skipped, (time.time() - t0) / 60, du),
                  flush=True)
    print("%s DONE: %d built, %d already present, %.1f min"
          % (name, done, skipped, (time.time() - t0) / 60), flush=True)


def ped2_train():
    R = f"{H}/vad/data/ped2/Train"
    return [(c, f"{R}/{c}") for c in sorted(os.listdir(R))
            if os.path.isdir(f"{R}/{c}")]


def ped2_test():
    R = f"{H}/vad/data/ped2/Test"
    segs = json.load(open(f"{H}/qpsweep/qp27/segments.json"))
    return [("clip%03d" % s["clip_index"], f"{R}/{s['clip']}")
            for s in sorted(segs, key=lambda x: x["clip_index"])]


def sh_test():
    segs = sorted(json.load(open(f"{H}/ds/shtech_official/segments.json")),
                  key=lambda s: s["clip_index"])
    return [("clip%03d" % s["clip_index"], s["source_path"]) for s in segs]


def sh_train():
    R = f"{H}/vad/data/shanghaitech"
    out = []
    for sp in ("SHANGHAI_Test", "SHANGHAI_TRAIN"):
        F = os.path.join(R, sp, "frames"); L = os.path.join(R, sp, "label")
        if not os.path.isdir(F):
            continue
        for c in sorted(os.listdir(F)):
            lp = os.path.join(L, c + ".npy")
            if not os.path.exists(lp):
                continue
            if np.load(lp).sum() == 0:
                out.append((c, os.path.join(F, c)))
    return out


JOBS = [("ped2-train", ped2_train, f"{H}/ds/v4/ped2_train"),
        ("ped2-test", ped2_test, f"{H}/ds/v4/ped2_test"),
        ("sh-test", sh_test, f"{H}/ds/v4/sh_test"),
        ("sh-train", sh_train, f"{H}/ds/v4/sh_train")]

only = sys.argv[1:] or None
for name, fn, outdir in JOBS:
    if only and name not in only:
        continue
    items = fn()
    print("=== %s: %d clips -> %s ===" % (name, len(items), outdir), flush=True)
    job(name, items, outdir)
print("PREP_V4_ALL_DONE")
