"""NWPU normal training video for the codec calibration (ECDF of s and r, c_s): the first training
video of every scene in sample.txt, first 960 frames, same encoder/decoder/grids as the test split.
Each video is streamed from the HF mirror to a temp dir, coded, parsed and deleted."""
import os, requests, shutil, subprocess, sys, tempfile, time
sys.argv = ["nwpu_run.py", "none"]
src = open("/home/user/vad/nwpu/nwpu_run.py").read().split('if __name__ == "__main__":')[0]; g = {}; exec(src, g)
OUT, HM, GRIDS, X265, disk_ok = g["OUT"], g["HM"], g["GRIDS"], g["X265"], g["disk_ok"]
REPO = "AnasKAN/NWPUCampusDataset"; NFR = 960
tree = requests.get(f"https://huggingface.co/api/datasets/{REPO}/tree/main?recursive=true", timeout=120).json()
tr = sorted(f["path"] for f in tree if f["type"] == "file" and "/Train/" in f["path"] and f["path"].endswith(".avi"))
scenes = sorted(set(s.split("_")[0] for s in open(f"{OUT}/sample.txt").read().split()))
pick = [next(p for p in tr if os.path.basename(p).startswith(s + "_")) for s in scenes if any(os.path.basename(p).startswith(s + "_") for p in tr)]
out = f"{OUT}/feat/train"; os.makedirs(out, exist_ok=True); n = 0
print("train videos", len(pick), flush=True)
for path in pick:
    v = os.path.basename(path)[:-4]; dst = f"{out}/{v}.npz"
    if os.path.exists(dst) and os.path.getsize(dst) > 0: continue
    while not disk_ok(): time.sleep(600)
    d = tempfile.mkdtemp(prefix="nwt_", dir=f"{OUT}/tmp")
    try:
        with requests.get(f"https://huggingface.co/datasets/{REPO}/resolve/main/{path}", stream=True, timeout=120) as r, open(f"{d}/v.avi", "wb") as o:
            r.raise_for_status(); [o.write(b) for b in r.iter_content(1 << 20)]
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", f"{d}/v.avi", "-frames:v", str(NFR), "-vsync", "passthrough",
                        "-pix_fmt", "yuv420p", "-c:v", "libx265", "-x265-params", X265, f"{d}/clip.265"],
                       check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.remove(f"{d}/v.avi")
        with open(f"{d}/hm.log", "w") as lg:
            subprocess.run([HM, "-b", "clip.265", "-o", "/dev/null"], cwd=d, check=True, stdout=lg, stderr=lg)
        subprocess.run(["python3", GRIDS, f"{d}/cu_decode_info.csv", f"{d}/hm.log", dst], check=True, stdout=subprocess.DEVNULL)
        n += 1; print("  codec train", v, flush=True)
    except Exception as e:
        print("  codec FAIL train", v, type(e).__name__, str(e)[:100], flush=True)
    finally:
        shutil.rmtree(d, ignore_errors=True)
print("TRAIN CODEC DONE (%d new)" % n, flush=True)
