#!/bin/bash
cd /home/user/vad; export PYTHONUSERBASE=/home/user/.local
python3 gemma_score.py --conditions image --image-scale 2.0 --prompt ped2 --cues gemma/nocues.json --segments /home/user/vad/h/ds/shtech_official/segments.json --gt /home/user/vad/h/ds/shtech_official/ground_truth.csv --frames-root /home/user/vad/gemma/sh_frames --concurrency 8 --out gemma/sh.json
echo SH DONE
