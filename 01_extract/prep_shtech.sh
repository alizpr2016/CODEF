#!/bin/bash
# ShanghaiTech test split (199 clips).  Codec features are computed per clip and
# the CU dump is deleted immediately, so disk stays flat instead of growing to
# several GB.
set -e
ROOT=/home/user/vad/data/shanghaitech/SHANGHAI_Test
OUT=/home/user/ds/shtech
HM=/home/user/vad/codes/HM/bin/TAppDecoderStatic
QP=27
mkdir -p "$OUT/feat"

python3 - <<'PY'
import csv, json, os
import numpy as np
ROOT = "/home/user/vad/data/shanghaitech/SHANGHAI_Test"
OUT = "/home/user/ds/shtech"
os.makedirs(OUT, exist_ok=True)
F, L = os.path.join(ROOT, "frames"), os.path.join(ROOT, "label")
segs, rows, g = [], [], 0
for i, c in enumerate(sorted(os.listdir(F))):
    lp = os.path.join(L, c + ".npy")
    if not os.path.exists(lp):
        print("  [skip] no label:", c); continue
    a = np.load(lp)
    imgs = [x for x in os.listdir(os.path.join(F, c)) if x.lower().endswith((".jpg", ".png"))]
    n = min(len(imgs), len(a))
    if len(imgs) != len(a):
        print(f"  [warn] {c}: {len(imgs)} frames vs {len(a)} labels -> using {n}")
    segs.append(dict(clip_index=len(segs), clip=c, count=n, source_start_global_gt=g))
    rows += [{"frame_idx": g + j, "label": int(a[j])} for j in range(n)]
    g += n
json.dump(segs, open(os.path.join(OUT, "segments.json"), "w"))
with open(os.path.join(OUT, "ground_truth.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["frame_idx", "label"]); w.writeheader(); w.writerows(rows)
lab = np.array([r["label"] for r in rows])
print(f"clips={len(segs)} frames={g} anomalous={int(lab.sum())} ({100*lab.mean():.1f}%)")
PY

i=0
for c in $(ls "$ROOT/frames" | sort); do
  d="$OUT/tmp/clip$(printf %03d $i)"
  if [ -s "$OUT/feat/clip$(printf %03d $i).npz" ]; then i=$((i+1)); continue; fi
  mkdir -p "$d"
  ffmpeg -y -loglevel error -pattern_type glob -i "$ROOT/frames/$c/*.jpg" \
    -vf "setpts=N/(30*TB)" -r 30 -vsync cfr -pix_fmt yuv420p -c:v libx265 \
    -x265-params "keyint=32:min-keyint=32:qp=$QP:bframes=0:b-adapt=0:ref=1" \
    "$d/clip.265" </dev/null 2>/dev/null
  ( cd "$d" && "$HM" -b clip.265 -o /dev/null > hm.log 2>&1 )
  python3 /home/user/clip_feats.py "$d/cu_decode_info.csv" \
      "$OUT/feat/clip$(printf %03d $i).npz"
  rm -rf "$d"
  i=$((i+1))
  [ $((i % 10)) -eq 0 ] && echo "  ...$i/199 clips, disk $(df -h /home/user | tail -1 | awk '{print $5}')"
done
rm -rf "$OUT/tmp"
echo "SHTECH CODEC PREP DONE ($i clips)"
