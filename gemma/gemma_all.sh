#!/bin/bash
# Gemma-4-31B on all four benchmarks, same scorer settings as Qwen.  Sequential, resumable.
cd /home/user/vad
export PYTHONUSERBASE=/home/user/.local
SH_ROOT=$(dirname "$(python3 -c 'import json;print(json.load(open("/home/user/vad/h/ds/shtech_official/segments.json"))[0]["source_path"])')")
[ -s gemma/ped2.json ] || python3 gemma_score.py --conditions image --image-scale 2.0 --prompt ped2 --cues gemma/nocues.json \
  --segments /home/user/vad/h/qpsweep/qp27/segments.json --gt /home/user/vad/data/ped2/ground_truth.csv \
  --frames-root /home/user/vad/data/ped2/Test --concurrency 8 --out gemma/ped2.json
echo PED2 DONE
[ -s gemma/sh.json ] || python3 gemma_score.py --conditions image --image-scale 2.0 --prompt ped2 --cues gemma/nocues.json \
  --segments /home/user/vad/h/ds/shtech_official/segments.json --gt /home/user/vad/h/ds/shtech_official/ground_truth.csv \
  --frames-root "$SH_ROOT" --concurrency 8 --out gemma/sh.json
echo SH DONE
python3 ub_run_gemma.py vlm
echo UB DONE
python3 av_run_gemma.py vlm
echo ALL GEMMA DONE
