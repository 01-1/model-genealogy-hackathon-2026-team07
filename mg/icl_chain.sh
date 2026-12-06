#!/bin/bash
# usage: icl_chain.sh <wait_pid_or_0> <logname> <minfree_mib> -- one or more icl_score.py argument strings (quoted)
WP=$1; LOG=/home/team07/work/celene/data/iclstyle/$2.log; MIN=$3; shift 3
if [ "$WP" != "0" ]; then while kill -0 $WP 2>/dev/null; do sleep 3; done; fi
export HF_HUB_CACHE=/home/team07/work/celene/hf_cache HF_HOME=/home/team07/work/celene/hf_cache HF_HUB_OFFLINE=0
cd ~/model-genealogy
for ARGS in "$@"; do
  for TRY in 1 2 3 4 5 6 7 8; do
    while true; do
      G=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | head -1)
      IDX=${G%%,*}; FREE=${G##*, }
      if [ "$FREE" -ge "$MIN" ]; then  # re-check after a pause so two launchers do not grab the same card
        sleep $((8 + RANDOM % 10)); F2=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $IDX)
        if [ "$F2" -ge "$MIN" ]; then FREE=$F2; break; fi
      fi
      sleep 10
    done
    echo "launch (try $TRY) on gpu $IDX free $FREE: $ARGS" >> $LOG
    if CUDA_VISIBLE_DEVICES=$IDX uv run --locked python /home/team07/work/celene/mg/icl_score.py $ARGS >> $LOG 2>&1; then break; fi
    sleep 15
  done
done
echo chain-done >> $LOG
