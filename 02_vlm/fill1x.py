"""Fill the 1x cells of ShanghaiTech and UBnormal on the FULL test sets.
Only the frames a schedule sends to the VLM need a 1x score, so we score the union of the call sets of the
Results rows (I-frames, adaptive, region-only adaptive, hybrid) with the same frozen setup as s1x.py
(PROMPTS['ped2'], JPEG q85, scale 1.0, concurrency 8).
  python3 fill1x.py count            # union sizes
  python3 fill1x.py shfetch          # all ShanghaiTech test frames from the S3 tars -> sh1x/frames (deleted after scoring)
  python3 fill1x.py sh | ub          # score the needed frames -> output/vlm_scores/fill1x_<ds>.json  {"c:n": p}
  python3 fill1x.py eval             # 1x rows on the full sets
The API key is read at runtime from the bench env (s1x.scorer) and never printed."""
import csv, json, os, shutil, subprocess, sys, tempfile, time
import numpy as np
exec(open("/home/user/vad/nl_eval.py").read().split("D = {}")[0])
_src = open("/home/user/vad/adapt_eval.py").read()
exec(_src[_src.index("def sched_adapt"):_src.index("def sched_uniform")].replace("def sched_adapt", "def sched_old"))
exec("\n".join(l for l in open("/home/user/vad/adapt_eval_reg.py").read().split("for ds in DS:")[0].splitlines() if not l.startswith("exec(")))
_d = open("/home/user/vad/adapt_diag.py").read()
exec(_d[_d.index("def sched_hybrid"):_d.index("def changes")])
import importlib.util
_sp = importlib.util.spec_from_file_location("s1x", "/home/user/vad/s1x.py"); s1x = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(s1x)
V = "/home/user/vad"


def load(ds):
    z = dict(np.load(f"{V}/cdf/nl_{ds}.npz")); z["it"] = z["intra"].astype(bool); return z


def schedules(z):
    clip, it, eb = z["clip"], z["it"], z["eb"]; S = {}
    first = np.zeros(len(clip), bool)
    for k in np.unique(clip): first[np.where(clip == k)[0][0]] = True
    S["I"] = it | first
    sig = (z["r"] + eb) / 2
    for t in (1.0, 0.5): S["AF%.2f" % t] = sched_old(clip, it, sig, t)
    for t in (1.0, 0.75): S["RR%.2f" % t] = sched_adapt(clip, it, eb, t, True)
    for t in (2.0, 1.0): S["RF%.2f" % t] = sched_adapt(clip, it, eb, t, False)
    S["H16_1.00"] = sched_hybrid(clip, it, eb, 1.0, 16); S["H16_-"] = sched_hybrid(clip, it, eb, 99, 16); S["H8_-"] = sched_hybrid(clip, it, eb, 99, 8)
    return S


def keys_of(z, mask):
    clip = z["clip"]; out = []
    for k in np.unique(clip):
        i = np.where(clip == k)[0]
        out += ["%d:%d" % (k, n) for n in np.where(mask[i])[0]]
    return out


def union(ds):
    z = load(ds); S = schedules(z); u = np.zeros(len(z["clip"]), bool)
    for v in S.values(): u |= v
    if os.environ.get("FILL_ALL"): u[:] = True
    return z, S, u


def store(ds):
    f = f"{V}/output/vlm_scores/fill1x_{ds}.json"
    return f, (json.load(open(f)) if os.path.exists(f) else {})


def mode_count():
    for ds in ("sh", "ub"):
        z, S, u = union(ds)
        print(ds, "frames", len(u), " ".join("%s %.1f%%" % (k, 100 * v.mean()) for k, v in S.items()), "| union %d (%.1f%%)" % (u.sum(), 100 * u.mean()), flush=True)


def mode_shfetch():
    import boto3
    segs = sorted(json.load(open(s1x.SEGS)), key=lambda s: s["clip_index"])
    want = {s["clip"] for s in segs}; root = s1x.SHROOT; os.makedirs(root, exist_ok=True)
    want -= {c for c in want if os.path.exists(f"{root}/{c}/.ok")}
    print("to fetch", len(want), "clips", flush=True)
    c = boto3.session.Session(profile_name="s3").client("s3", endpoint_url=os.environ["S3_ENDPOINT"], region_name="us-east-1")
    n = 0; t0 = time.time(); cnt = {}
    for key in ("vad/data/shanghaitech_test.tar", "vad/data/shanghaitech_train.tar"):
        if not want - set(cnt): break
        body = c.get_object(Bucket=os.environ["S3_BUCKET"], Key=key)["Body"]
        with tarfile.open(fileobj=body, mode="r|") as tf:
            for m in tf:
                parts = m.name.split("/")
                if "frames" in parts and m.isfile():
                    i = parts.index("frames")
                    if len(parts) > i + 2 and parts[i + 1] in want:
                        d = f"{root}/{parts[i + 1]}"; os.makedirs(d, exist_ok=True)
                        with open(f"{d}/{parts[-1]}", "wb") as fo: shutil.copyfileobj(tf.extractfile(m), fo)
                        cnt[parts[i + 1]] = cnt.get(parts[i + 1], 0) + 1; n += 1
                        if n % 5000 == 0:
                            print("  fetched %d frames  %.0f min" % (n, (time.time() - t0) / 60), flush=True)
                            if not s1x.disk_ok(): return
    for k in cnt: open(f"{root}/{k}/.ok", "w").close()
    print("SHFETCH DONE", n, "frames", len(cnt), "clips", flush=True)


def mode_sh():
    z, S, u = union("sh"); f, res = store("sh"); rcc = s1x.scorer()
    segs = sorted(json.load(open(s1x.SEGS)), key=lambda s: s["clip_index"]); t0 = time.time(); fr = 0
    for k in np.unique(z["clip"]):
        s = segs[k]; i = np.where(z["clip"] == k)[0]; ns = [n for n in np.where(u[i])[0] if "%d:%d" % (k, n) not in res]
        if not ns: continue
        d = f"{s1x.SHROOT}/{s['clip']}"
        names = sorted(x for x in os.listdir(d) if x.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".bmp")))
        assert len(names) >= s["count"] == len(i), (s["clip"], len(names), s["count"], len(i))
        sc = s1x.score_files(rcc, [f"{d}/{names[n]}" for n in ns])
        for n, x in zip(ns, sc): res["%d:%d" % (k, n)] = 0.5 if x is None else x
        json.dump(res, open(f, "w")); fr += len(ns); el = time.time() - t0
        print("  sh %s %d fr  total %d  %.2f fr/s  %.0f min" % (s["clip"], len(ns), fr, fr / el, el / 60), flush=True)
    print("SH FILL DONE", len(res), "of", int(u.sum()), flush=True)


def mode_ub():
    z, S, u = union("ub"); f, res = store("ub"); rcc = s1x.scorer()
    sys.path.insert(0, V)
    sp = importlib.util.spec_from_file_location("ubr", f"{V}/ub_run.py"); ubr = importlib.util.module_from_spec(sp); sp.loader.exec_module(ubr)
    zz = ubr.open_zip(); man = sorted(csv.DictReader(open(f"{V}/ub/test_manifest.csv")), key=lambda r: r["video"])
    os.makedirs(f"{V}/ub/tmp", exist_ok=True); t0 = time.time(); fr = 0
    for k in np.unique(z["clip"]):
        v = man[k]["video"]; i = np.where(z["clip"] == k)[0]; ns = [n for n in np.where(u[i])[0] if "%d:%d" % (k, n) not in res]
        if not ns: continue
        if not s1x.disk_ok(): return
        d = tempfile.mkdtemp(prefix="ubfill_", dir=f"{V}/ub/tmp")
        try:
            src = ubr.fetch(zz, v, d)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vsync", "passthrough", f"{d}/%05d.png"], check=True, stdin=subprocess.DEVNULL)
            os.remove(src)
            names = sorted(x for x in os.listdir(d) if x.endswith(".png"))
            assert len(names) == len(i), (v, len(names), len(i))
            sc = s1x.score_files(rcc, [f"{d}/{names[n]}" for n in ns])
            for n, x in zip(ns, sc): res["%d:%d" % (k, n)] = 0.5 if x is None else x
            json.dump(res, open(f, "w")); fr += len(ns); el = time.time() - t0
            print("  ub %d %s %d fr  total %d  %.2f fr/s  %.0f min" % (k, v, len(ns), fr, fr / el, el / 60), flush=True)
        except Exception as e:
            print("  ub FAIL", v, type(e).__name__, str(e)[:120], flush=True)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    print("UB FILL DONE", len(res), "of", int(u.sum()), flush=True)


def mode_eval():
    for ds in ("sh", "ub"):
        z, S, u = union(ds); f, res = store(ds); lab, clip, cov = z["lab"], z["clip"], float(z["cov"])
        p1 = np.full(len(lab), np.nan)
        for k in np.unique(clip):
            i = np.where(clip == k)[0]
            for n in np.where(u[i])[0]:
                x = res.get("%d:%d" % (k, n))
                if x is not None: p1[i[n]] = x
        miss = int((u & np.isnan(p1)).sum())
        print("== %s  frames %d  1x scored %d of %d needed (missing %d)" % (NM[ds], len(lab), int((~np.isnan(p1)).sum()), int(u.sum()), miss), flush=True)
        if miss: print("   incomplete; skipped", flush=True); continue
        q1 = np.nan_to_num(p1, nan=0.5); v2 = cm(z["p"], clip)
        old = [(0.62 * cov, z["s95"]), (0.5, z["r"])]; reg = [(0.62 * cov, z["mb"]), (0.5, z["eb"])]
        rows = [("13 I-frames only", "I", None), ("14 I-frames + frame", "I", old), ("15 I-frames + region", "I", reg), ("16 I-frames + frame + region", "I", old + reg),
                ("20 adaptive frame+region tau=1.0", "AF1.00", old + reg), ("21 adaptive frame+region tau=0.5", "AF0.50", old + reg),
                ("26 region-only reset tau=1.0", "RR1.00", reg), ("27 region-only reset tau=0.75", "RR0.75", reg),
                ("28 region-only fixed tau=2.0", "RF2.00", reg), ("29 region-only fixed tau=1.0", "RF1.00", reg),
                ("33 hybrid G=16 tau=1.0", "H16_1.00", reg), ("34 hybrid G=16 no trigger", "H16_-", reg), ("35 hybrid G=8 no trigger", "H8_-", reg)]
        print("   row                                 calls%   1x AUC    2x AUC (same schedule)   1x vs full VLM 2x [CI]", flush=True)
        for name, sk, parts in rows:
            call = S[sk]
            def score(q):
                h = hold_calls(q, clip, call)
                return cm(h, clip) if parts is None else gate_fuse(h, parts)
            a1 = score(q1); a2 = score(z["p"]); d = boot(lab, clip, a1, v2)
            print("   %-36s %5.1f%%   %.4f    %.4f                   %+.4f [%+.4f,%+.4f]" % (name, 100 * call.mean(), auc(lab, a1), auc(lab, a2),
                  auc(lab, a1) - auc(lab, v2), d[0], d[1]), flush=True)
    print("FILL EVAL DONE", flush=True)


import tarfile
{"count": mode_count, "shfetch": mode_shfetch, "sh": mode_sh, "ub": mode_ub, "eval": mode_eval}[sys.argv[1]]()
