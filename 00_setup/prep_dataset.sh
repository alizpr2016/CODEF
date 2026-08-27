#!/bin/bash
# Encode one dataset's test clips with the corrected low-delay GOP and extract
# codec metadata.  Bitstreams are removed as soon as they are decoded so the
# disk footprint stays flat.
#   usage: prep_dataset.sh <frames_root> <out_dir> <qp> [glob]
set -e
FRAMES_ROOT="$1"; OUT="$2"; QP="${3:-27}"; PAT="${4:-*.jpg}"
HM=/home/user/vad/codes/HM/bin/TAppDecoderStatic
mkdir -p "$OUT"
: > "$OUT/.segs"
i=0; gt0=0
for cd in $(ls -d "$FRAMES_ROOT"/*/ | sort); do
  clip=$(basename "$cd")
  n=$(ls "$cd"/$PAT 2>/dev/null | wc -l)
  [ "$n" -eq 0 ] && continue
  d="$OUT/work/clip$(printf %03d $i)"
  mkdir -p "$d"
  if [ ! -s "$d/cu_decode_info.csv" ]; then
    ffmpeg -y -loglevel error -pattern_type glob -i "$cd/$PAT" \
      -vf "setpts=N/(30*TB)" -r 30 -vsync cfr -pix_fmt yuv420p -c:v libx265 \
      -x265-params "keyint=32:min-keyint=32:qp=$QP:bframes=0:b-adapt=0:ref=1" \
      "$d/clip.265" </dev/null 2>/dev/null
    ( cd "$d" && "$HM" -b clip.265 -o /dev/null > hm.log 2>&1 )
  fi
  pocs=$(cut -d, -f1 "$d/cu_decode_info.csv" | tail -n +2 | sort -un | wc -l)
  [ "$pocs" -ne "$n" ] && echo "  [WARN] $clip: frames=$n but POCs=$pocs"
  echo "$i $clip $n $gt0" >> "$OUT/.segs"
  rm -f "$d/clip.265" "$d/hm.log"
  gt0=$((gt0+n)); i=$((i+1))
  [ $((i % 5)) -eq 0 ] && echo "  ...$i clips, $gt0 frames, disk $(df -h /home/user | tail -1 | awk '{print $5}')"
done
python3 - "$OUT/.segs" "$OUT/segments.json" <<'PY'
import sys, json
segs = []
for line in open(sys.argv[1]):
    i, clip, n, g0 = line.split()
    segs.append(dict(clip_index=int(i), clip=clip, count=int(n),
                     source_start_global_gt=int(g0)))
json.dump(segs, open(sys.argv[2], "w"))
print("clips=%d  frames=%d -> %s" % (len(segs), sum(s["count"] for s in segs), sys.argv[2]))
PY
