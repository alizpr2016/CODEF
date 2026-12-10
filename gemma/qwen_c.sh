#!/bin/bash
cd /home/user/vad; export PYTHONUSERBASE=/home/user/.local HOME=/home/user/vad/h
for d in ped2 sh ub av; do timeout 5000 python3 gemma/gemma_eval.py $d; done; echo QWEN C DONE
