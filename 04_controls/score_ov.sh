#!/bin/bash
for c in random codec_mv codec_mvr pixel; do
  python3 /home/user/run_cue_conditions.py --stride 1 --concurrency 4 \
    --conditions image --image-scale 2.0 --prompt ped2 \
    --cues /home/user/cues_qp27.json \
    --segments /home/user/qpsweep/qp27/segments.json \
    --gt /home/user/vad/data/ped2/ground_truth.csv \
    --frames-root /home/user/ov_ped2/$c \
    --out /home/user/ovlp_$c.json 2>&1 | grep -E "image " | sed "s|^|  $c |"
done
