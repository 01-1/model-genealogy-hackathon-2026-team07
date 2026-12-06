#!/bin/bash
# wait for a running reference job (if any) to finish, then run the scoring queue
cd /home/team07/work/celene
MN_SPLIT=${MN_SPLIT:-45} exec python3 mg/mn_run.py ${1:-refs,public,unseen,rest}
