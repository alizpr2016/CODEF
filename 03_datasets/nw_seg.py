"""Codec grids for long NWPU test videos in GOP-aligned segments (512 frames = 16 GOPs of 32), each coded as its own
stream with the paper's x265 settings (fixed QP, closed GOP, scenecut off), parsed separately and concatenated.
Needed because the grid extraction of a whole 1080p video of 5-6.6k frames exceeds the 6 GB RAM."""
import os, shutil, subprocess, tempfile, numpy as np
V = "/home/user/vad"; OUT = f"{V}/nwpu"; SEG = 512
HM = f"{V}/codes/HM/bin/TAppDecoderStatic"; GRIDS = f"{V}/codes/01_extract/clip_grids3.py"
X265 = "keyint=32:min-keyint=32:qp=27:scenecut=0"
for v in ("D035_01", "D047_01", "D155_01", "D236_01"):
    dst = f"{OUT}/feat/test/{v}.npz"
    if os.path.exists(dst): continue
    src = f"{OUT}/data/videos/Test/{v}.avi"
    n = int(subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v", "-show_entries",
                            "stream=nb_read_packets", "-of", "csv=p=0", src], capture_output=True, text=True).stdout.strip())
    parts = []
    for a in range(0, n, SEG):
        b = min(a + SEG, n); sp = f"{OUT}/feat/seg/{v}_{a:05d}.npz"; os.makedirs(f"{OUT}/feat/seg", exist_ok=True)
        if os.path.exists(sp):
            z = np.load(sp); parts.append({k: z[k] for k in z.files}); continue
        d = tempfile.mkdtemp(prefix="nws_", dir=f"{OUT}/tmp")
        try:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vf",
                            "trim=start_frame=%d:end_frame=%d,setpts=PTS-STARTPTS" % (a, b), "-vsync", "passthrough",
                            "-pix_fmt", "yuv420p", "-c:v", "libx265", "-x265-params", X265, f"{d}/clip.265"],
                           check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with open(f"{d}/hm.log", "w") as lg:
                subprocess.run([HM, "-b", "clip.265", "-o", "/dev/null"], cwd=d, check=True, stdout=lg, stderr=lg)
            subprocess.run(["python3", GRIDS, f"{d}/cu_decode_info.csv", f"{d}/hm.log", f"{d}/g.npz"], check=True, stdout=subprocess.DEVNULL)
            shutil.copy(f"{d}/g.npz", sp); z = np.load(sp); parts.append({k: z[k] for k in z.files})
            assert len(parts[-1]["poc"]) == b - a, (v, a, len(parts[-1]["poc"]), b - a)
            print(v, "segment", a, b, flush=True)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    out = {}
    for k in parts[0]:
        if k == "disthist":
            m = max(len(p[k]) for p in parts)
            out[k] = sum(np.pad(p[k], [(0, m - len(p[k]))] + [(0, 0)] * (p[k].ndim - 1)) for p in parts)
        elif k == "poc":
            off, acc = 0, []
            for p in parts: acc.append(p[k] + off); off += len(p[k])
            out[k] = np.concatenate(acc)
        else: out[k] = np.concatenate([p[k] for p in parts])
    np.savez(dst, **out); print(v, "DONE frames", len(out["poc"]), "of", n, flush=True)
print("SEG DONE", flush=True)
