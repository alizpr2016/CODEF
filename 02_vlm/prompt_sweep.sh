#!/bin/bash
for pr in ped2 generic minimal; do
  for c in plain random codec_mv; do
    if [ "$c" = "plain" ]; then ROOT=/home/user/vad/data/ped2/Test; else ROOT=/home/user/ov_ped2/$c; fi
    OUT=/home/user/ps_${pr}_${c}.json
    [ -s "$OUT" ] && continue
    python3 /home/user/run_cue_conditions.py --stride 1 --concurrency 12 \
      --conditions image --image-scale 2.0 --prompt $pr \
      --cues /home/user/cues_qp27.json --segments /home/user/qpsweep/qp27/segments.json \
      --gt /home/user/vad/data/ped2/ground_truth.csv --frames-root $ROOT \
      --out $OUT 2>&1 | grep -E "image " | sed "s|^|  prompt=$pr cond=$c |"
  done
done
echo PROMPT_SWEEP_DONE
