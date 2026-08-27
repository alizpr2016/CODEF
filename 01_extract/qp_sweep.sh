#!/bin/bash
# How good is the codec motion statistic as a function of the operating point?
# Only the bitstream side changes here, so no VLM calls are needed at all.
# Bitstreams are deleted as we go; only the CU dumps are kept.
set -e
SRC=/home/user/vad/data/ped2/Test
HM=/home/user/vad/codes/HM/bin/TAppDecoderStatic
OUT=/home/user/qpsweep
CLIPS=$(ls -d $SRC/Test0*[0-9] | grep -v _gt | sort)

for QP in "$@"; do
  i=0; gt0=0
  mkdir -p $OUT/qp$QP
  : > $OUT/qp$QP/.segs
  for cd in $CLIPS; do
    clip=$(basename "$cd")
    n=$(ls "$cd"/*.tif 2>/dev/null | wc -l)
    d=$OUT/qp$QP/work/clip$(printf %03d $i)
    mkdir -p "$d"
    if [ ! -s "$d/cu_decode_info.csv" ]; then
      ffmpeg -y -loglevel error -pattern_type glob -i "$cd/*.tif" \
        -vf "setpts=N/(30*TB)" -r 30 -vsync cfr -pix_fmt yuv420p -c:v libx265 \
        -x265-params "keyint=32:min-keyint=32:qp=$QP:bframes=0:b-adapt=0:ref=1" \
        "$d/clip.265" </dev/null 2>/dev/null
      ( cd "$d" && "$HM" -b clip.265 -o /dev/null > hm.log 2>&1 )
    fi
    sz=$(stat -c%s "$d/clip.265" 2>/dev/null || echo 0)
    echo "$i $clip $n $gt0 $sz" >> $OUT/qp$QP/.segs
    rm -f "$d/clip.265" "$d/hm.log"
    gt0=$((gt0+n)); i=$((i+1))
  done
  python3 - "$OUT/qp$QP/.segs" "$OUT/qp$QP/segments.json" <<'PY'
import sys, json
segs=[]; tot=0
for line in open(sys.argv[1]):
    i, clip, n, g0, sz = line.split()
    tot += int(sz)
    segs.append(dict(clip_index=int(i), clip=clip, count=int(n),
                     source_start_global_gt=int(g0)))
json.dump(segs, open(sys.argv[2], "w"))
print("  total bitstream bytes = %d" % tot)
PY
  echo "qp$QP ready  ($(df -h /home/user | tail -1 | awk '{print $5}') disk used)"
done
