#!/bin/bash
# The semantic branch must read what the decoder actually reconstructs, not the
# pristine dataset frame, or the compressed-domain claim is only half tested.
# This regenerates Ped2 at the selected operating point and writes the decoder's
# own output as PNG frames.
set -e
SRC=/home/user/vad/data/ped2/Test
HM=/home/user/vad/codes/HM/bin/TAppDecoderStatic
OUT=/home/user/recon_ped2
QP=27
mkdir -p "$OUT"
i=0
for cd in $(ls -d $SRC/Test0*[0-9] | grep -v _gt | sort); do
  clip=$(basename "$cd")
  d="$OUT/$clip"
  if [ -d "$d" ] && [ "$(ls "$d" 2>/dev/null | wc -l)" -gt 0 ]; then i=$((i+1)); continue; fi
  mkdir -p "$d"
  w=$(python3 -c "from PIL import Image;import glob;print(Image.open(sorted(glob.glob('$cd/*.tif'))[0]).size[0])")
  h=$(python3 -c "from PIL import Image;import glob;print(Image.open(sorted(glob.glob('$cd/*.tif'))[0]).size[1])")
  tmp=$(mktemp -d)
  ffmpeg -y -loglevel error -pattern_type glob -i "$cd/*.tif" \
    -vf "setpts=N/(30*TB)" -r 30 -vsync cfr -pix_fmt yuv420p -c:v libx265 \
    -x265-params "keyint=32:min-keyint=32:qp=$QP:bframes=0:b-adapt=0:ref=1" \
    "$tmp/clip.265" </dev/null 2>/dev/null
  ( cd "$tmp" && "$HM" -b clip.265 -o recon.yuv > hm.log 2>&1 )
  ffmpeg -y -loglevel error -f rawvideo -pix_fmt yuv420p -s ${w}x${h} \
    -i "$tmp/recon.yuv" "$d/%06d.png" </dev/null 2>/dev/null
  rm -rf "$tmp"
  echo "  $clip: $(ls $d | wc -l) reconstructed frames (${w}x${h})"
  i=$((i+1))
done
echo "RECON DONE: $(du -sh $OUT | cut -f1)"
