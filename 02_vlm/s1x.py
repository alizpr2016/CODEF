#!/usr/bin/env python3
"""VLM at 1x (no upsampling) on a label-blind sample: the first test clip of each scene.
Same frozen prompt PROMPTS['ped2'], JPEG q85, P(YES) from logprobs, as the 2x runs.
  python3 s1x.py ub        # UBnormal, streamed from the remote zip -> ub/vlm1x/<video>.json
  python3 s1x.py shfetch   # stream ShanghaiTech frames of the sample clips out of the S3 tar
  python3 s1x.py sh        # ShanghaiTech -> output/vlm_scores/sh_s1_sample.json (keys clip_index:i)
The API key is read at runtime from the bench env and never printed."""
import base64, io, json, os, shutil, subprocess, sys, tarfile, tempfile, time, types
import concurrent.futures as cf

H = "/home/user"; V = f"{H}/vad"; UB = f"{V}/ub"
SCALE, JPEGQ, CONC = 1.0, 85, 8
SHROOT = f"{V}/sh1x/frames"
SEGS = f"{V}/h/ds/shtech_official/segments.json"


def disk_ok():
    u = int(subprocess.run(["df", "--output=pcent", "/"], capture_output=True, text=True).stdout.split()[-1].rstrip("%"))
    if u > 75: print("disk %d%% > 75%%, stop" % u, flush=True)
    return u <= 75


def scorer():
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
    return rcc


def score_files(rcc, paths):
    from PIL import Image
    tmpl = rcc.PROMPTS["ped2"]
    def one(f):
        im = Image.open(f).convert("RGB")
        if SCALE != 1.0:
            im = im.resize((int(im.width * SCALE), int(im.height * SCALE)), Image.LANCZOS)
        b = io.BytesIO(); im.save(b, "JPEG", quality=JPEGQ)
        p, _ = rcc.call(base64.b64encode(b.getvalue()).decode(), None, max_tokens=400, tmpl=tmpl)
        return p
    with cf.ThreadPoolExecutor(CONC) as ex:
        return list(ex.map(one, paths))


def sh_sample():
    segs = sorted(json.load(open(SEGS)), key=lambda s: s["clip_index"])
    seen, out = set(), []
    for s in segs:
        sc = s["clip"][:2]
        if sc not in seen: seen.add(sc); out.append(s)
    return out


def shfetch():
    import boto3
    want = {s["clip"] for s in sh_sample()}
    os.makedirs(SHROOT, exist_ok=True)
    done = {c for c in want if os.path.isdir(f"{SHROOT}/{c}") and os.path.exists(f"{SHROOT}/{c}/.ok")}
    if done == want: print("SHFETCH DONE (cached)", flush=True); return
    c = boto3.session.Session(profile_name="s3").client("s3", endpoint_url=os.environ["S3_ENDPOINT"], region_name="us-east-1")
    n = 0; t0 = time.time(); cnt = {}; want = want - done
    for key in ("vad/data/shanghaitech_test.tar", "vad/data/shanghaitech_train.tar"):
      if not want - set(cnt): break
      body = c.get_object(Bucket=os.environ["S3_BUCKET"], Key=key)["Body"]
      with tarfile.open(fileobj=body, mode="r|") as tf:
          for m in tf:
              parts = m.name.split("/")
              if "frames" in parts and m.isfile():
                  i = parts.index("frames")
                  if i + 2 < len(parts) + 1 and len(parts) > i + 2 and parts[i + 1] in want:
                      d = f"{SHROOT}/{parts[i + 1]}"; os.makedirs(d, exist_ok=True)
                      with open(f"{d}/{parts[-1]}", "wb") as fo: shutil.copyfileobj(tf.extractfile(m), fo)
                      cnt[parts[i + 1]] = cnt.get(parts[i + 1], 0) + 1; n += 1
              if n and n % 2000 == 0: print("  fetched %d frames  %.0f min" % (n, (time.time() - t0) / 60), flush=True)
    for k in cnt: open(f"{SHROOT}/{k}/.ok", "w").close()
    print("SHFETCH DONE", n, "frames", cnt, flush=True)


def sh():
    rcc = scorer(); dst = f"{V}/output/vlm_scores/sh_s1_sample.json"
    res = json.load(open(dst)) if os.path.exists(dst) else {"keys": [], "scores": [], "unparsed": 0}
    have = set(res["keys"]); t0 = time.time(); fr = 0
    for s in sh_sample():
        d = f"{SHROOT}/{s['clip']}"
        names = sorted(n for n in os.listdir(d) if n.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".bmp")))
        assert len(names) >= s["count"], (s["clip"], len(names), s["count"])
        keys = ["%d:%d" % (s["clip_index"], i) for i in range(s["count"])]
        if all(k in have for k in keys): continue
        sc = score_files(rcc, [f"{d}/{names[i]}" for i in range(s["count"])])
        res["unparsed"] += sum(x is None for x in sc)
        res["keys"] += keys; res["scores"] += [0.5 if x is None else x for x in sc]
        json.dump(res, open(dst, "w")); fr += len(sc); el = time.time() - t0
        print("  sh %s %d fr  %.2f fr/s  %.0f min" % (s["clip"], len(sc), fr / el, el / 60), flush=True)
    print("SH1X DONE", len(res["keys"]), "frames", flush=True)


def ub():
    sys.path.insert(0, V)
    import importlib.util
    sp = importlib.util.spec_from_file_location("ubr", f"{V}/ub_run.py"); ubr = importlib.util.module_from_spec(sp); sp.loader.exec_module(ubr)
    rcc = scorer(); z = ubr.open_zip()
    out = f"{UB}/vlm1x"; os.makedirs(out, exist_ok=True); os.makedirs(f"{UB}/tmp", exist_ok=True)
    seen, vids = set(), []
    for v in ubr.names("test"):
        sc = v.split("_scene_")[1].split("_")[0]
        if sc not in seen: seen.add(sc); vids.append(v)
    print("UB sample", len(vids), "videos", flush=True)
    t0 = time.time(); fr = 0
    for k, v in enumerate(vids):
        dst = f"{out}/{v}.json"
        if os.path.exists(dst): continue
        if not disk_ok(): return
        d = tempfile.mkdtemp(prefix="ub1x_", dir=f"{UB}/tmp")
        try:
            src = ubr.fetch(z, v, d)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vsync", "passthrough", f"{d}/%05d.png"],
                           check=True, stdin=subprocess.DEVNULL)
            os.remove(src)
            names = sorted(f for f in os.listdir(d) if f.endswith(".png"))
            sc = score_files(rcc, [f"{d}/{n}" for n in names])
            json.dump({"video": v, "frames": len(names), "unparsed": sum(x is None for x in sc),
                       "scores": [0.5 if x is None else x for x in sc]}, open(dst, "w"))
            fr += len(names); el = time.time() - t0
            print("  ub %d/%d %s %d fr  %.2f fr/s  %.0f min" % (k + 1, len(vids), v, len(names), fr / el, el / 60), flush=True)
        except Exception as e:
            print("  ub FAIL", v, type(e).__name__, str(e)[:100], flush=True)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    print("UB1X DONE", flush=True)


if __name__ == "__main__":
    {"ub": ub, "sh": sh, "shfetch": shfetch}[sys.argv[1]]()
