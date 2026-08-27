#!/bin/bash
set -e
SRC=/home/user/vad/data/ped2/Test
HM=/home/user/vad/codes/HM/bin/TAppDecoderStatic
OUT=/home/user/gop27
declare -A CFG
CFG[hierB_k8]="keyint=8:min-keyint=8:qp=27"
CFG[lowdelay_k8]="keyint=8:min-keyint=8:qp=27:bframes=0:b-adapt=0:ref=1"
for cfg in hierB_k8 lowdelay_k8; do
  i=0
  for cd in $(ls -d $SRC/Test0*[0-9] | grep -v _gt | sort); do
    d=$OUT/$cfg/work/clip$(printf %03d $i); mkdir -p "$d"
    if [ ! -s "$d/cu_decode_info.csv" ]; then
      ffmpeg -y -loglevel error -pattern_type glob -i "$cd/*.tif" \
        -vf "setpts=N/(30*TB)" -r 30 -vsync cfr -pix_fmt yuv420p -c:v libx265 \
        -x265-params "${CFG[$cfg]}" "$d/clip.265" </dev/null 2>/dev/null
      ( cd "$d" && "$HM" -b clip.265 -o /dev/null > hm.log 2>&1 )
    fi
    sz=$(stat -c%s "$d/clip.265" 2>/dev/null || echo 0)
    echo "$sz" >> $OUT/$cfg.sizes
    rm -f "$d/clip.265" "$d/hm.log"
    i=$((i+1))
  done
  echo "$cfg done, total bytes $(paste -sd+ $OUT/$cfg.sizes | bc)"
done
