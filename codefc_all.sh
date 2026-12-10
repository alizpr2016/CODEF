#!/bin/bash
cd /home/user/vad; export HOME=/home/user/vad/h PYTHONUSERBASE=/home/user/.local
for t in qp gop sens ablate perm; do timeout 9000 python3 codefc_all.py $t > codefc_$t.log 2>&1; done
