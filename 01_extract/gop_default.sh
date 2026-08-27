#!/bin/bash
# Decode Ped2 encoded with the encoder's own hierarchical-B GOP, keeping the
# decoder log so the reference picture lists survive for POC normalisation.
set -e
SRC=/home/user/vad/data/ped2/Test
HM=/home/user/vad/codes/HM/bin/TAppDecoderStatic
OUT=/home/user/gopdef/work
i=0
for cd in $(ls -d $SRC/Test0*[0-9] | grep -v _gt | sort); do
  d=$OUT/clip$(printf %03d $i); mkdir -p "$d"
  if [ ! -s "$d/hm.log" ]; then
    ffmpeg -y -loglevel error -pattern_type glob -i "$cd/*.tif" \
      -vf "setpts=N/(30*TB)" -r 30 -vsync cfr -pix_fmt yuv420p -c:v libx265 \
      -x265-params "keyint=8:min-keyint=8:qp=27" "$d/clip.265" </dev/null 2>/dev/null
    ( cd "$d" && "$HM" -b clip.265 -o /dev/null > hm.log 2>&1 )
    rm -f "$d/clip.265"
  fi
  i=$((i+1))
done
echo "default-GOP decode done ($i clips, reference lists kept)"
