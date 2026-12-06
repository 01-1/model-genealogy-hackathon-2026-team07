#!/bin/bash
# wait for the null generation to finish, then run the scoring queue
cd /home/team07/work/celene
while pgrep -f "[m]n_gen.py" > /dev/null; do sleep 3; done
exec python3 mg/mn_run.py refs,public,unseen,rest
