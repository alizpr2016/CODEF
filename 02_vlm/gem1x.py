"""Gemma-4-31B at 1x (native resolution) on every test frame of the four benchmarks, for the main comparison
(reference = frozen VLM on every frame at 1x).  Same frozen prompt PROMPTS['ped2'], JPEG q85, P(YES) from logprobs,
same scorer (run_cue_conditions.py); only endpoint/key/model differ.  Output keys "clip:n" aligned with cdf/nl_<ds>.npz.
  python3 gem1x.py ped2 | av | ub | sh      (sh needs sh1x/frames from fill1x.py shfetch)
The key is read from ~/vad/vlm2.env at run time and never printed."""
import base64, concurrent.futures as cf, csv, importlib.util, io, json, os, shutil, subprocess, sys, tempfile, time, types
import numpy as np
V = "/home/user/vad"; CONC = 8; JPEGQ = 85


def disk_ok():
    u = int(subprocess.run(["df", "--output=pcent", "/"], capture_output=True, text=True).stdout.split()[-1].rstrip("%"))
    if u > 75: print("disk %d%% > 75%%, stop" % u, flush=True)
    return u <= 75


def scorer():
    key = None
    for line in open(f"{V}/vlm2.env"):
        if line.strip().startswith("GEMMA_API_KEY="): key = line.strip().split("=", 1)[1].strip().strip('"')
    if not key.startswith("ah-"): key = "ah-" + key
    env = {"VLM_URL": os.environ["GEMMA_URL"], "VLM_API_KEY": key, "VLM_MODEL": "gemma-4-31B-it"}
    src = open(f"{V}/codes/02_vlm/run_cue_conditions.py").read(); assert src.count("ENV = load_env()") == 1
    rcc = types.ModuleType("rcc"); rcc.__dict__["__ENV__"] = env
    exec(compile(src.replace("ENV = load_env()", "ENV = __ENV__"), "run_cue_conditions.py", "exec"), rcc.__dict__)
    print("scorer model", rcc.MODEL, flush=True); return rcc


def score_images(rcc, ims):
    tmpl = rcc.PROMPTS["ped2"]
    def one(im):
        if isinstance(im, str):
            from PIL import Image
            im = Image.open(im).convert("RGB")
        b = io.BytesIO(); im.save(b, "JPEG", quality=JPEGQ)
        p, _ = rcc.call(base64.b64encode(b.getvalue()).decode(), None, max_tokens=400, tmpl=tmpl)
        return 0.5 if p is None else p
    with cf.ThreadPoolExecutor(CONC) as ex: return list(ex.map(one, ims))


def main(ds):
    from PIL import Image
    z = np.load(f"{V}/cdf/nl_{ds}.npz"); clip = z["clip"]
    f = f"{V}/output/vlm_scores/gem1x_{ds}.json"; res = json.load(open(f)) if os.path.exists(f) else {}
    rcc = scorer(); t0 = time.time(); fr = 0
    if ds in ("ped2", "sh"):
        segs = sorted(json.load(open(f"{V}/h/qpsweep/qp27/segments.json" if ds == "ped2" else f"{V}/h/ds/shtech_official/segments.json")),
                      key=lambda s: s["clip_index"])
        root = f"{V}/data/ped2/Test" if ds == "ped2" else f"{V}/sh1x/frames"
    if ds == "ub":
        sp = importlib.util.spec_from_file_location("ubr", f"{V}/ub_run.py"); ubr = importlib.util.module_from_spec(sp)
        sys.path.insert(0, V); sp.loader.exec_module(ubr); zz = ubr.open_zip()
        man = sorted(csv.DictReader(open(f"{V}/ub/test_manifest.csv")), key=lambda r: r["video"]); os.makedirs(f"{V}/ub/tmp", exist_ok=True)
    if ds == "av":
        d0 = f"{V}/data/avenue/testing_videos"; avs = sorted(x for x in os.listdir(d0) if x.endswith(".avi"))
    for k in np.unique(clip):
        i = np.where(clip == k)[0]; ns = [n for n in range(len(i)) if "%d:%d" % (k, n) not in res]
        if not ns: continue
        if not disk_ok(): return
        tmp = None
        try:
            if ds in ("ped2", "sh"):
                s = segs[k]; d = f"{root}/{s['clip']}"; name = s["clip"]
                names = sorted(x for x in os.listdir(d) if x.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".bmp")))
                assert len(names) >= s["count"] == len(i), (s["clip"], len(names), s["count"], len(i))
                ims = [Image.open(f"{d}/{names[n]}").convert("RGB") for n in ns]
            elif ds == "ub":
                name = man[k]["video"]; tmp = tempfile.mkdtemp(prefix="gem1x_", dir=f"{V}/ub/tmp")
                src = ubr.fetch(zz, name, tmp)
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vsync", "passthrough", f"{tmp}/%05d.png"], check=True, stdin=subprocess.DEVNULL)
                os.remove(src); names = sorted(x for x in os.listdir(tmp) if x.endswith(".png")); assert len(names) == len(i), (name, len(names), len(i))
                ims = [f"{tmp}/{names[n]}" for n in ns]  # opened lazily in score_images (memory)
            else:
                name = avs[k]; src = f"{d0}/{name}"
                w, h = map(int, subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height", "-of", "csv=p=0", src],
                                               capture_output=True, text=True).stdout.strip().split(","))
                raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", src, "-vsync", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                     capture_output=True, check=True).stdout
                a = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3); assert len(a) == len(i), (name, len(a), len(i))
                q2 = json.load(open(f"{V}/av/vlm/{os.path.splitext(name)[0]}.json"))["scores"]
                assert np.allclose(np.asarray(q2, float), z["p"][i]), ("Avenue order mismatch", name)
                ims = [Image.fromarray(a[n]) for n in ns]
            sc = score_images(rcc, ims)
            for n, x in zip(ns, sc): res["%d:%d" % (k, n)] = x
            json.dump(res, open(f, "w")); fr += len(ns); el = time.time() - t0
            print("  %s %d %s %d fr  total %d  %.2f fr/s  %.0f min" % (ds, k, name, len(ns), fr, fr / el, el / 60), flush=True)
        except AssertionError as e:
            print("  %s ASSERT %s" % (ds, e), flush=True); raise
        except Exception as e:
            print("  %s FAIL %d %s %s" % (ds, k, type(e).__name__, str(e)[:120]), flush=True)
        finally:
            if tmp: shutil.rmtree(tmp, ignore_errors=True)
    print("GEM1X %s DONE %d of %d" % (ds, len(res), len(clip)), flush=True)


main(sys.argv[1])
