#!/bin/bash
set -e
ROOT=/home/user/ds/shtech_official/frames
OUT=/home/user/ds/shtech_official
HM=/home/user/vad/codes/HM/bin/TAppDecoderStatic
mkdir -p "$OUT/feat"
i=0
for c in $(python3 -c "
import json
for s in sorted(json.load(open(/home/user/ds/shtech_official/segments.json)), key=lambda x: x[clip_index]):
    print(s[clip])"); do
  f="$OUT/feat/clip$(printf %03d $i).npz"
  if [ ! -s "$f" ]; then
    d=$(mktemp -d)
    ffmpeg -y -loglevel error -pattern_type glob -i "$ROOT/$c/*.jpg" \
      -vf "setpts=N/(30*TB)" -r 30 -vsync cfr -pix_fmt yuv420p -c:v libx265 \
      -x265-params "keyint=32:min-keyint=32:qp=27:bframes=0:b-adapt=0:ref=1" \
      "$d/clip.265" </dev/null 2>/dev/null
    ( cd "$d" && "$HM" -b clip.265 -o /dev/null > hm.log 2>&1 )
    python3 /home/user/clip_feats.py "$d/cu_decode_info.csv" "$f" >/dev/null
    rm -rf "$d"
  fi
  i=$((i+1))
  [ $((i % 10)) -eq 0 ] && echo "  ...$i/107 clips, disk $(df -h /home/user | tail -1 | awk "{print \$5}")"
done
echo "SH-OFFICIAL CODEC DONE ($i clips)"
