#!/bin/bash
for s in $(seq 0 9); do
  OUT=/home/user/seedsc_$s.json
  [ -s "$OUT" ] && continue
  python3 /home/user/run_cue_conditions.py --stride 1 --concurrency 10 \
    --conditions image --image-scale 2.0 --prompt ped2 \
    --cues /home/user/cues_qp27.json --segments /home/user/qpsweep/qp27/segments.json \
    --gt /home/user/vad/data/ped2/ground_truth.csv \
    --frames-root /home/user/ov_seeds/seed$s --out $OUT 2>&1 \
    | grep -E "image " | sed "s|^|  seed$s |"
done
echo SEEDSCORE_DONE
