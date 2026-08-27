#!/usr/bin/env python3
"""Give the VLM temporal context.

Single-frame scoring cannot express Avenue's anomalies: throwing, running and
wrong-direction walking are defined by how the scene changes, not by what is in
one picture.  Removing the prompt's category list changed almost nothing
(0.6422 -> 0.6576), so the limit is the input, not the wording.

Here the model receives a short strip of frames sampled around t and is asked
about the strip.  Everything else -- prompt style, log-probability read-out,
temperature -- is unchanged.
"""
import argparse, base64, csv, io, json, math, os, time
import concurrent.futures as cf
import urllib.request
import numpy as np
from PIL import Image

YES = {"yes", "yeah", "yep", "true"}
NO = {"no", "nope", "false"}

env = {}
for line in open(os.path.expanduser("~/vad/hm_version/.env")):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1); env[k.strip()] = v.strip().strip('"')
URL, KEY, MODEL = env["VLM_URL"], env["VLM_API_KEY"], env.get("VLM_MODEL")

NL = chr(10)
PROMPT_SINGLE = (
    "A fixed camera watches a public walkway. In ordinary footage people simply "
    "walk through the scene. Anything that departs from that -- an unusual "
    "object, an unusual action, unusual motion, or anything a person would "
    "notice as out of the ordinary -- counts as abnormal." + NL +
    "Does this frame show anything abnormal? "
    "Answer with exactly one word: YES or NO.")
PROMPT_STRIP = (
    "A fixed camera watches a public walkway. The image shows {n} frames of the "
    "same scene in time order, left to right, a fraction of a second apart. In "
    "ordinary footage people simply walk through the scene at a steady pace. "
    "Anything that departs from that -- an unusual object, an unusual or fast "
    "action, motion against the flow, an object being thrown or dropped, or "
    "anything a person would notice as out of the ordinary -- counts as "
    "abnormal." + NL +
    "Comparing the frames, is anything abnormal happening? "
    "Answer with exactly one word: YES or NO.")


def p_yes(ch):
    content = (ch.get("logprobs") or {}).get("content") or []
    start = 0
    for i, e in enumerate(content):
        if "</think>" in e.get("token", ""):
            start = i + 1
    for e in content[start:] or content:
        t = e.get("token", "").strip().lower()
        if t in YES or t in NO:
            py = pn = 0.0
            for alt in (e.get("top_logprobs") or []):
                s = alt["token"].strip().lower(); p = math.exp(alt["logprob"])
                if s in YES: py += p
                elif s in NO: pn += p
            return py / (py + pn) if py + pn > 0 else (1.0 if t in YES else 0.0)
    return None


def ask(b64, prompt, retries=3):
    body = json.dumps({"model": MODEL, "max_tokens": 400, "temperature": 0,
                       "logprobs": True, "top_logprobs": 20,
                       "messages": [{"role": "user", "content": [
                           {"type": "text", "text": prompt},
                           {"type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}]}).encode()
    for a in range(retries):
        try:
            req = urllib.request.Request(URL, data=body, headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
            with urllib.request.urlopen(req, timeout=240) as r:
                return p_yes(json.loads(r.read())["choices"][0])
        except Exception:
            if a == retries - 1: return None
            time.sleep(1.5 * (a + 1))
    return None


def auc(lab, sc):
    lab = np.asarray(lab, int); sc = np.asarray(sc, float)
    npos, nneg = int((lab == 1).sum()), int((lab == 0).sum())
    if npos == 0 or nneg == 0: return float("nan")
    o = np.argsort(sc, kind="mergesort"); r = np.empty(len(sc)); ss = sc[o]; i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]: j += 1
        r[o[i:j + 1]] = 0.5 * (i + j) + 1.0; i = j + 1
    return (r[lab == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--frames-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-frames", type=int, default=3)
    ap.add_argument("--gap", type=int, default=5, help="frames between strip entries")
    ap.add_argument("--scale", type=float, default=1.0, help="per-tile scale")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--concurrency", type=int, default=6)
    a = ap.parse_args()

    segs = sorted(json.load(open(a.segments)), key=lambda s: s["source_start_global_gt"])
    gt = [int(float(r["label"])) for r in csv.DictReader(open(a.gt))]
    items = []
    for s in segs:
        for i in range(0, s["count"], a.stride):
            items.append((s["clip"], i, s["count"], gt[s["source_start_global_gt"] + i]))
    print(f"frames={len(items)} anomalous={sum(x[3] for x in items)} "
          f"n_frames={a.n_frames} gap={a.gap} scale={a.scale}")

    names = {}
    def load(clip, idx):
        if clip not in names:
            names[clip] = sorted(n for n in os.listdir(os.path.join(a.frames_root, clip))
                                 if n.lower().endswith((".tif", ".tiff", ".jpg", ".png", ".bmp")))
        idx = max(0, min(idx, len(names[clip]) - 1))
        return Image.open(os.path.join(a.frames_root, clip, names[clip][idx])).convert("RGB")

    t0 = time.time(); done = [0]
    def work(it):
        clip, i, n, lab = it
        offs = [i - (a.n_frames - 1 - k) * a.gap for k in range(a.n_frames)]
        tiles = [load(clip, o) for o in offs]
        if a.scale != 1.0:
            tiles = [t.resize((int(t.width * a.scale), int(t.height * a.scale)), Image.LANCZOS)
                     for t in tiles]
        W = sum(t.width for t in tiles) + 4 * (len(tiles) - 1)
        H = max(t.height for t in tiles)
        strip = Image.new("RGB", (W, H), (255, 255, 255))
        x = 0
        for t in tiles:
            strip.paste(t, (x, 0)); x += t.width + 4
        b = io.BytesIO(); strip.save(b, "JPEG", quality=88)
        p = ask(base64.b64encode(b.getvalue()).decode(),
                PROMPT_STRIP.format(n=a.n_frames))
        done[0] += 1
        if done[0] % 200 == 0:
            print(f"  {done[0]}/{len(items)}  {done[0]/(time.time()-t0):.1f}/s", flush=True)
        return p, lab

    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        rows = list(ex.map(work, items))
    sc = [r[0] if r[0] is not None else 0.5 for r in rows]
    lab = [r[1] for r in rows]
    bad = sum(1 for r in rows if r[0] is None)
    print(f"  strip({a.n_frames}x gap {a.gap}) AUC = {auc(lab, sc):.4f}  "
          f"unique={len(set(round(s,6) for s in sc))}  unparsed={bad}  "
          f"({time.time()-t0:.0f}s)")
    json.dump({"image": {"scores": sc, "labels": lab,
                         "keys": [f"{c}:{i}" for c, i, _, _ in items]}},
              open(a.out, "w"))


if __name__ == "__main__":
    main()
