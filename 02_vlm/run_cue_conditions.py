#!/usr/bin/env python3
"""Three matched conditions under one generic prompt, scored continuously.

  image       decoded RGB frame only                (what a VLM sees today)
  image+text  RGB frame plus the HEVC motion report (item 1)
  text        the motion report alone, no pixels    (VAD without RGB)

Scoring (item 2): the answer is constrained to a single token, YES or NO, and
the score is P(YES) read from the token logprobs.  That replaces a 6-value
discrete score with a continuous one, so AUC stops being dominated by ties.
"""
import argparse, base64, csv, io, json, math, os, sys, threading, time
import concurrent.futures as cf
import urllib.request, urllib.error
import numpy as np
from PIL import Image

PROMPT = (
    "A fixed camera watches a pedestrian walkway. Normal activity is people "
    "walking. Abnormal activity is anything else: a vehicle, bicycle, "
    "skateboard, cart or motorcycle on the walkway, or a person running, "
    "falling, or fighting.\n"
    "{cue}"
    "Does this frame show abnormal activity? "
    "Answer with exactly one word: YES or NO."
)

PROMPTS = {
    'ped2': 'A fixed camera watches a pedestrian walkway. Normal activity is people walking. Abnormal activity is anything else: a vehicle, bicycle, skateboard, cart or motorcycle on the walkway, or a person running, falling, or fighting.\n{cue}Does this frame show abnormal activity? Answer with exactly one word: YES or NO.',
    'generic': 'A fixed camera watches a public walkway. In ordinary footage people simply walk through the scene. Anything that departs from that -- an unusual object, an unusual action, unusual motion, or anything a person would notice as out of the ordinary -- counts as abnormal.\n{cue}Does this frame show anything abnormal? Answer with exactly one word: YES or NO.',
    'minimal': 'A fixed surveillance camera watches a walkway where people normally just walk.\n{cue}Is anything abnormal happening in this frame? Answer with exactly one word: YES or NO.',
}

YES = {"yes", "yeah", "yep", "true"}
NO = {"no", "nope", "false"}


def load_env():
    e = {}
    for line in open(os.path.expanduser("~/vad/hm_version/.env")):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            e[k.strip()] = v.strip().strip('"')
    return e


ENV = load_env()
URL, KEY, MODEL = ENV["VLM_URL"], ENV["VLM_API_KEY"], ENV.get("VLM_MODEL")


def p_yes_from_logprobs(choice):
    """P(YES) at the answer token.  Returns None when no answer token is found."""
    lp = choice.get("logprobs") or {}
    content = lp.get("content") or []
    start = 0
    for i, e in enumerate(content):
        if "</think>" in e.get("token", ""):
            start = i + 1
    for e in content[start:] or content:
        tok = e.get("token", "").strip().lower()
        if tok in YES or tok in NO:
            py = pn = 0.0
            for alt in (e.get("top_logprobs") or [{"token": e["token"], "logprob": e["logprob"]}]):
                t = alt["token"].strip().lower()
                p = math.exp(alt["logprob"])
                if t in YES:
                    py += p
                elif t in NO:
                    pn += p
            if py + pn > 0:
                return py / (py + pn)
            return 1.0 if tok in YES else 0.0
    return None


def call(image_b64, cue_text, max_tokens=400, retries=3, tmpl=None):
    tmpl = tmpl or PROMPT
    parts = [{"type": "text",
              "text": tmpl.format(cue=(cue_text + "\n") if cue_text else "")}]
    if image_b64:
        parts.append({"type": "image_url",
                      "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}})
    body = json.dumps({"model": MODEL, "max_tokens": max_tokens, "temperature": 0,
                       "logprobs": True, "top_logprobs": 20,
                       "messages": [{"role": "user", "content": parts}]}).encode()
    for a in range(retries):
        try:
            req = urllib.request.Request(URL, data=body, headers={
                "Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
            with urllib.request.urlopen(req, timeout=240) as r:
                out = json.loads(r.read())
            ch = out["choices"][0]
            return p_yes_from_logprobs(ch), ch["message"]["content"][-60:]
        except Exception as exc:
            if a == retries - 1:
                return None, f"ERR {type(exc).__name__}"
            time.sleep(1.5 * (a + 1))
    return None, "ERR"


def _min_cue(e):
    """One sentence instead of a table.  The full report invites the model to
    deliberate over every number, which measurably hurt accuracy."""
    objs = e["objects"]
    if not objs:
        return "Motion measured from the video bitstream: nothing is moving."
    big = max(o["area_pct"] for o in objs)
    fast = max(o["peak_speed"] for o in objs)
    return ("Motion measured from the video bitstream: {} moving regions; the "
            "largest covers {:.1f}% of the frame; the fastest moves {:.1f} "
            "pixels per frame.").format(len(objs), big, fast)


def auc(lab, sc):
    lab = np.asarray(lab, int); sc = np.asarray(sc, float)
    ok = np.isfinite(sc); lab, sc = lab[ok], sc[ok]
    npos, nneg = int((lab == 1).sum()), int((lab == 0).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    o = np.argsort(sc, kind="mergesort"); r = np.empty(len(sc)); ss = sc[o]; i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        r[o[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return (r[lab == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cues", default=os.path.expanduser("~/cues_ped2.json"))
    ap.add_argument("--segments", default=os.path.expanduser("~/fullped2/C/segments.json"))
    ap.add_argument("--gt", default=os.path.expanduser("~/vad/data/ped2/ground_truth.csv"))
    ap.add_argument("--frames-root", default=os.path.expanduser("~/vad/data/ped2/Test"))
    ap.add_argument("--out", default=os.path.expanduser("~/cue_conditions.json"))
    ap.add_argument("--conditions", nargs="+", default=["image", "image+text", "text"])
    ap.add_argument("--stride", type=int, default=1, help="take every Nth frame")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens-image", type=int, default=400)
    ap.add_argument("--image-scale", type=float, default=1.0)
    ap.add_argument("--prompt", default="ped2", choices=list(PROMPTS))
    ap.add_argument("--cache-images", action="store_true",
                    help="keep encoded frames in RAM; only safe for small runs")
    ap.add_argument("--jpeg-quality", type=int, default=85)
    ap.add_argument("--clips", nargs="*", default=None,
                    help="restrict to these clip names")
    ap.add_argument("--max-tokens-text", type=int, default=3000)
    args = ap.parse_args()

    cues = json.load(open(args.cues))
    segs = sorted(json.load(open(args.segments)), key=lambda s: s["source_start_global_gt"])
    gt = [int(float(r["label"])) for r in csv.DictReader(open(args.gt))]

    items = []          # (key, clip_name, local_idx, label)
    for s in segs:
        if args.clips and s["clip"] not in args.clips:
            continue
        for i in range(0, s["count"], args.stride):
            items.append((f"{s['clip_index']}:{i}", s["clip"], i,
                          gt[s["source_start_global_gt"] + i]))
    print(f"frames to score: {len(items)}  anomalous={sum(x[3] for x in items)}")

    img_cache = {}
    name_cache = {}
    lock = threading.Lock()

    def _clip_names(d):
        with lock:
            if d in name_cache:
                return name_cache[d]
        ns = sorted(n for n in os.listdir(d)
                    if n.lower().endswith((".tif", ".tiff", ".jpg", ".jpeg",
                                           ".png", ".bmp")))
        with lock:
            name_cache[d] = ns
        return ns

    def jpeg(clip, idx):
        key = (clip, idx)
        if args.cache_images:
            with lock:
                if key in img_cache:
                    return img_cache[key]
        d = os.path.join(args.frames_root, clip)
        names = _clip_names(d)
        im = Image.open(os.path.join(d, names[idx])).convert("RGB")
        if args.image_scale != 1.0:
            im = im.resize((int(im.width * args.image_scale),
                            int(im.height * args.image_scale)), Image.LANCZOS)
        b = io.BytesIO(); im.save(b, "JPEG", quality=args.jpeg_quality)
        v = base64.b64encode(b.getvalue()).decode()
        if args.cache_images:
            with lock:
                img_cache[key] = v
        return v

    results = {}
    for cond in args.conditions:
        t0 = time.time(); done = [0]

        def work(it):
            key, clip, idx, lab = it
            if "min" in cond:
                cue = _min_cue(cues[key])
            elif "text" in cond:
                cue = cues[key]["text"]
            else:
                cue = None
            img = jpeg(clip, idx) if cond.startswith("image") else None
            p, tail = call(img, cue, max_tokens=(args.max_tokens_text
                                                 if cue else args.max_tokens_image),
                           tmpl=PROMPTS[args.prompt])
            done[0] += 1
            if done[0] % 200 == 0:
                el = time.time() - t0
                print(f"    {cond}: {done[0]}/{len(items)}  {done[0]/el:.1f} calls/s", flush=True)
            return key, p, lab, tail

        with cf.ThreadPoolExecutor(args.concurrency) as ex:
            rows = list(ex.map(work, items))
        scores = [r[1] for r in rows]; labs = [r[2] for r in rows]
        n_bad = sum(1 for s in scores if s is None)
        clean = [s if s is not None else 0.5 for s in scores]
        a = auc(labs, clean)
        uniq = len(set(round(s, 6) for s in clean))
        print(f"  {cond:<12} AUC={a:.4f}  unique_scores={uniq}  unparsed={n_bad}  "
              f"({time.time()-t0:.0f}s)")
        results[cond] = dict(auc=a, unique=uniq, unparsed=n_bad,
                             scores=clean, labels=labs,
                             keys=[r[0] for r in rows])
    json.dump(results, open(args.out, "w"))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
