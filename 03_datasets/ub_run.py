#!/usr/bin/env python3
"""UBnormal through the paper's exact pipeline, one video at a time, streamed
from the remote zip and deleted after use.  Resumable: finished videos are skipped.

  python3 ub_run.py codec   # x265 (paper params) -> instrumented HM -> clip_grids3
                            #   test split (211) then normal training split (186)
  python3 ub_run.py vlm     # frozen PROMPTS['ped2'], 2x LANCZOS, JPEG q85,
                            #   P(YES) from logprobs, every frame, test split only
Both stop if / exceeds 80 %.
"""
import concurrent.futures as cf, base64, importlib.util, io, json, os, shutil
import subprocess, sys, tempfile, time

H = "/home/user"
V = f"{H}/vad"
UB = f"{V}/ub"
sys.path.insert(0, V)
from ub_remote import open_zip

HM = f"{V}/codes/HM/bin/TAppDecoderStatic"
GRIDS = f"{V}/codes/01_extract/clip_grids3.py"
X265 = "keyint=32:min-keyint=32:qp=27:scenecut=0"     # identical to prep_v4.py
SCALE, JPEGQ, CONC = 2.0, 85, 8                       # identical to the paper's VLM run


def disk_ok():
    u = int(subprocess.run(["df", "--output=pcent", "/"], capture_output=True, text=True)
            .stdout.split()[-1].rstrip("%"))
    if u > 80:
        print("DISK GUARD: %d%% > 80%%, stopping" % u, flush=True)
    return u <= 80


def names(split):
    out = []
    for kind in (("normal", "abnormal") if split == "test" else ("normal",)):
        f = f"{UB}/splits/{kind}_{'test' if split == 'test' else 'training'}_video_names.txt"
        out += [x.strip() for x in open(f).read().split() if x.strip()]
    return sorted(out)


def member(v):
    return "Scene%s/%s.mp4" % (v.split("_")[2], v)


def fetch(z, v, d):
    p = f"{d}/{v}.mp4"
    with open(p, "wb") as f:
        f.write(z.read(member(v)))
    return p


def codec():
    z = open_zip()
    for split in ("test", "train"):
        out = f"{UB}/feat/{split}"; os.makedirs(out, exist_ok=True)
        vids = names(split); t0 = time.time(); n = 0
        for v in vids:
            dst = f"{out}/{v}.npz"
            if os.path.exists(dst) and os.path.getsize(dst) > 0:
                continue
            if not disk_ok():
                return
            d = tempfile.mkdtemp(prefix="ubc_", dir=f"{UB}/tmp")
            try:
                src = fetch(z, v, d)
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src,
                                "-vf", "setpts=N/(30*TB)", "-r", "30", "-vsync", "cfr",
                                "-pix_fmt", "yuv420p", "-c:v", "libx265",
                                "-x265-params", X265, f"{d}/clip.265"],
                               check=True, stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                os.remove(src)
                with open(f"{d}/hm.log", "w") as lg:
                    subprocess.run([HM, "-b", "clip.265", "-o", "/dev/null"],
                                   cwd=d, check=True, stdout=lg, stderr=lg)
                subprocess.run(["python3", GRIDS, f"{d}/cu_decode_info.csv",
                                f"{d}/hm.log", dst], check=True,
                               stdout=subprocess.DEVNULL)
                n += 1
            except Exception as e:
                print("  codec FAIL", v, type(e).__name__, str(e)[:100], flush=True)
            finally:
                shutil.rmtree(d, ignore_errors=True)
            if n and n % 10 == 0:
                print("  codec %s %d/%d  %.1f min" % (split, n, len(vids), (time.time() - t0) / 60), flush=True)
        print("CODEC %s DONE (%d new)" % (split, n), flush=True)
    print("CODEC ALL DONE", flush=True)


def vlm():
    # The original ~/vad/hm_version/.env is gone; the same endpoint and model are
    # configured in the bench project's env (PILOT_A_*).  Read them at runtime and
    # hand them to the unchanged scorer -- the key is never copied or printed.
    e = {}
    for line in open(f"{H}/bench/codes/.env"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, val = line.split("=", 1); e[k.strip()] = val.strip().strip('"')
    env = {"VLM_URL": e["PILOT_A_API_BASE_URL"].rstrip("/") + "/chat/completions",
           "VLM_API_KEY": e["PILOT_A_API_KEY"], "VLM_MODEL": e["PILOT_A_API_MODEL"]}
    assert env["VLM_MODEL"] == "qwen3vl-30b", "unexpected model"
    import types
    src = open(f"{V}/codes/02_vlm/run_cue_conditions.py").read()
    assert src.count("ENV = load_env()") == 1
    rcc = types.ModuleType("rcc"); rcc.__dict__["__ENV__"] = env
    exec(compile(src.replace("ENV = load_env()", "ENV = __ENV__"), "run_cue_conditions.py", "exec"), rcc.__dict__)
    print("scorer model", rcc.MODEL, "endpoint host", rcc.URL.split("/")[2], flush=True)
    from PIL import Image
    tmpl = rcc.PROMPTS["ped2"]
    z = open_zip()
    out = f"{UB}/vlm"; os.makedirs(out, exist_ok=True)
    vids = names("test"); t0 = time.time(); frames = 0
    for k, v in enumerate(vids):
        dst = f"{out}/{v}.json"
        if os.path.exists(dst):
            continue
        if not disk_ok():
            return
        d = tempfile.mkdtemp(prefix="ubv_", dir=f"{UB}/tmp")
        try:
            src = fetch(z, v, d)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src,
                            "-vsync", "passthrough", f"{d}/%05d.png"], check=True,
                           stdin=subprocess.DEVNULL)
            os.remove(src)
            fr = sorted(f for f in os.listdir(d) if f.endswith(".png"))

            def one(name):
                im = Image.open(f"{d}/{name}").convert("RGB")
                im = im.resize((int(im.width * SCALE), int(im.height * SCALE)), Image.LANCZOS)
                b = io.BytesIO(); im.save(b, "JPEG", quality=JPEGQ)
                p, _ = rcc.call(base64.b64encode(b.getvalue()).decode(), None,
                                max_tokens=400, tmpl=tmpl)
                return p

            with cf.ThreadPoolExecutor(CONC) as ex:
                sc = list(ex.map(one, fr))
            bad = sum(s is None for s in sc)
            json.dump({"video": v, "frames": len(fr), "unparsed": bad,
                       "scores": [0.5 if s is None else s for s in sc]}, open(dst, "w"))
            frames += len(fr)
            el = time.time() - t0
            print("  vlm %d/%d %s  %d fr  unparsed %d  %.2f fr/s  %.0f min" % (
                k + 1, len(vids), v, len(fr), bad, frames / el, el / 60), flush=True)
        except Exception as e:
            print("  vlm FAIL", v, type(e).__name__, str(e)[:100], flush=True)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    print("VLM ALL DONE", flush=True)


if __name__ == "__main__":
    os.makedirs(f"{UB}/tmp", exist_ok=True)
    {"codec": codec, "vlm": vlm}[sys.argv[1]]()
