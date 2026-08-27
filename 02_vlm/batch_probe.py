#!/usr/bin/env python3
"""Score several consecutive frames in one call.

Unlike the strip, each frame is sent as its own image, so spatial resolution is
not traded away; the model sees its neighbours as context and answers once per
frame. The score for frame k is read from the log-probabilities of the k-th
answer token, so the read-out stays continuous.
"""
import argparse, base64, csv, io, json, math, os, time
import concurrent.futures as cf
import urllib.request
import numpy as np
from PIL import Image

YES = {"yes", "yeah", "yep", "true", "y"}
NO = {"no", "nope", "false", "n"}
NL = chr(10)

env = {}
for line in open(os.path.expanduser("~/vad/hm_version/.env")):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, v = line.split("=", 1); env[k.strip()] = v.strip().strip('"')
URL, KEY, MODEL = env["VLM_URL"], env["VLM_API_KEY"], env.get("VLM_MODEL")

HEAD = ("A fixed camera watches a public walkway. In ordinary footage people "
        "simply walk through the scene. Anything that departs from that -- an "
        "unusual object, an unusual action, unusual motion, or anything a "
        "person would notice as out of the ordinary -- counts as abnormal.")
TAIL = ("The {n} images above are consecutive frames from that camera. "
        "For each frame in order, say whether anything abnormal is happening. "
        "Answer with exactly {n} words separated by commas, each YES or NO, "
        "and nothing else.")


def answers_from_logprobs(ch, n):
    """p(YES) at each of the first n answer tokens after any reasoning block."""
    content = (ch.get("logprobs") or {}).get("content") or []
    start = 0
    for i, e in enumerate(content):
        if "</think>" in e.get("token", ""):
            start = i + 1
    out = []
    for e in content[start:]:
        t = e.get("token", "").strip().lower().strip(",")
        if t in YES or t in NO:
            py = pn = 0.0
            for alt in (e.get("top_logprobs") or []):
                s = alt["token"].strip().lower().strip(",")
                p = math.exp(alt["logprob"])
                if s in YES: py += p
                elif s in NO: pn += p
            out.append(py / (py + pn) if py + pn > 0 else (1.0 if t in YES else 0.0))
            if len(out) == n:
                break
    return out


def ask(b64s, retries=3):
    n = len(b64s)
    parts = [{"type": "text", "text": HEAD}]
    for b in b64s:
        parts.append({"type": "image_url",
                      "image_url": {"url": f"data:image/jpeg;base64,{b}"}})
    parts.append({"type": "text", "text": TAIL.format(n=n)})
    body = json.dumps({"model": MODEL, "max_tokens": 400, "temperature": 0,
                       "logprobs": True, "top_logprobs": 20,
                       "messages": [{"role": "user", "content": parts}]}).encode()
    for a in range(retries):
        try:
            req = urllib.request.Request(URL, data=body, headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
            with urllib.request.urlopen(req, timeout=300) as r:
                return answers_from_logprobs(json.loads(r.read())["choices"][0], n)
        except Exception:
            if a == retries - 1: return []
            time.sleep(1.5 * (a + 1))
    return []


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
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=8)
    a = ap.parse_args()

    segs = sorted(json.load(open(a.segments)), key=lambda s: s["source_start_global_gt"])
    gt = [int(float(r["label"])) for r in csv.DictReader(open(a.gt))]
    names = {}

    def load(clip, idx):
        if clip not in names:
            names[clip] = sorted(n for n in os.listdir(os.path.join(a.frames_root, clip))
                                 if n.lower().endswith((".tif", ".tiff", ".jpg", ".png", ".bmp")))
        im = Image.open(os.path.join(a.frames_root, clip, names[clip][idx])).convert("RGB")
        if a.scale != 1.0:
            im = im.resize((int(im.width * a.scale), int(im.height * a.scale)), Image.LANCZOS)
        b = io.BytesIO(); im.save(b, "JPEG", quality=85)
        return base64.b64encode(b.getvalue()).decode()

    groups = []
    for s in segs:
        idxs = list(range(0, s["count"], a.stride))
        for k in range(0, len(idxs), a.batch):
            chunk = idxs[k:k + a.batch]
            groups.append((s["clip"], chunk,
                           [gt[s["source_start_global_gt"] + i] for i in chunk]))
    total = sum(len(g[1]) for g in groups)
    print(f"frames={total} groups={len(groups)} batch={a.batch} scale={a.scale}")

    t0 = time.time(); done = [0]
    def work(g):
        clip, idxs, labs = g
        ps = ask([load(clip, i) for i in idxs])
        done[0] += 1
        if done[0] % 100 == 0:
            print(f"  {done[0]}/{len(groups)} groups  "
                  f"{done[0]*a.batch/(time.time()-t0):.1f} frames/s", flush=True)
        if len(ps) != len(idxs):
            ps = (ps + [0.5] * len(idxs))[:len(idxs)]
            return clip, idxs, labs, ps, False
        return clip, idxs, labs, ps, True

    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        rows = list(ex.map(work, groups))
    sc = []; lab = []; ok = 0
    for clip, idxs, labs, ps, good in rows:
        sc += ps; lab += labs; ok += int(good)
    print(f"  batch={a.batch} AUC = {auc(lab, sc):.4f}  "
          f"groups_with_full_answer={ok}/{len(rows)}  "
          f"unique={len(set(round(s,6) for s in sc))}  ({time.time()-t0:.0f}s)")
    json.dump({"image": {"scores": sc, "labels": lab}}, open(a.out, "w"))


if __name__ == "__main__":
    main()
