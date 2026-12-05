#!/bin/bash
# (matched-batching rerun: same 1786 items as the original student extractions)
# Wait for a GPU with < 2 GB in use, then extract activations for the two missing Gemma-12B models
# (control 1332faaf and public student 378bfb1c), one at a time. Re-checks nvidia-smi before each launch.
cd /home/team07/model-genealogy
OUT=/home/team07/work/celene/data/rot/acts1786; mkdir -p $OUT; LOG=/home/team07/work/celene/data/logs; W=$LOG/rot_extract_wait2.log
free_gpu() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<2000{print $1}' | head -1; }
for m in 1332faafd21c4f19a6ed208fd74dd9dd 378bfb1c096146f58c5224584dffc505; do
  tries=0
  while [ ! -s $OUT/$m.npz ] && [ $tries -lt 3 ]; do
    g=$(free_gpu)
    if [ -z "$g" ]; then sleep 15; continue; fi
    sleep 4; g2=$(free_gpu)   # confirm it is still free (not a job between two loads)
    if [ "$g" != "$g2" ]; then continue; fi
    echo "$(date) $m -> GPU $g" >> $W
    CUDA_VISIBLE_DEVICES=$g HF_HUB_OFFLINE=1 uv run --locked python /home/team07/work/celene/mg/extract_acts_keys.py henryac/$m $OUT/$m.npz --keys-from /home/team07/work/celene/data/acts/d0f25bd646a345d3823c4b1b238c7103.npz > $LOG/acts_$m.rot1786.log 2>&1
    echo "$(date) $m exit $?" >> $W
    tries=$((tries+1))
  done
done
echo "$(date) ROT_EXTRACT2_DONE" >> $W
