#!/bin/bash
cd /home/user/vad; export PYTHONUSERBASE=/home/user/.local HOME=/home/user/vad/h
python3 mk_nw.py
nice -n 5 python3 paper19nw.py > p19nw.log 2>&1
nice -n 5 python3 rev1nw.py A > rev1nw_A.log 2>&1
nice -n 5 python3 rev1nw.py B > rev1nw_B.log 2>&1
echo NWALL DONE >> p19nw.log
