#!/bin/bash
# Same comparison on the COMPLETE Ped2 test set (12 clips, 2010 frames).
set -e
SRC=/home/user/vad/data/ped2/Test
HM=/home/user/vad/codes/HM/bin/TAppDecoderStatic
OUT=/home/user/fullped2
QP=32
declare -A CFG
CFG[A]="keyint=8:min-keyint=8:qp=$QP"
CFG[C]="keyint=32:min-keyint=32:qp=$QP:bframes=0:b-adapt=0:ref=1"

CLIPS=$(ls -d $SRC/Test0*[0-9] | grep -v _gt | sort)

for cfg in A C; do
  i=0; gt0=0
  : > $OUT.$cfg.segs
  mkdir -p $OUT/$cfg
  for cd in $CLIPS; do
    clip=$(basename $cd)
    n=$(ls $cd/*.tif 2>/dev/null | wc -l)
    d=$OUT/$cfg/work/clip$(printf %03d $i)
    mkdir -p "$d"
    if [ ! -s "$d/cu_decode_info.csv" ]; then
      ffmpeg -y -loglevel error -pattern_type glob -i "$cd/*.tif" \
        -vf "setpts=N/(30*TB)" -r 30 -vsync cfr -pix_fmt yuv420p \
        -c:v libx265 -x265-params "${CFG[$cfg]}" "$d/clip.265" </dev/null 2>/dev/null
      ( cd "$d" && "$HM" -b clip.265 -o recon.yuv > hm.log 2>&1 )
      rm -f "$d/recon.yuv"
    fi
    pocs=$(cut -d, -f1 "$d/cu_decode_info.csv" | tail -n +2 | sort -un | wc -l)
    echo "$i $clip $n $gt0 $pocs $(stat -c%s $d/clip.265)" >> $OUT.$cfg.segs
    gt0=$((gt0+n)); i=$((i+1))
  done
  python3 - "$OUT.$cfg.segs" "$OUT/$cfg/segments.json" <<'PY'
import sys, json
segs=[]
for line in open(sys.argv[1]):
    i,clip,n,g0,pocs,size = line.split()
    if int(pocs)!=int(n):
        print(f"  [WARN] {clip}: frames={n} but POCs={pocs}  <-- COUNT MISMATCH")
    segs.append(dict(clip_index=int(i),clip=clip,start=int(g0),count=int(n),
                     source_start_global_gt=int(g0)))
json.dump(segs, open(sys.argv[2],"w"), indent=1)
tot=sum(int(l.split()[5]) for l in open(sys.argv[1]))
print(f"  total bitstream bytes = {tot}")
PY
  echo "config $cfg ready"
done
