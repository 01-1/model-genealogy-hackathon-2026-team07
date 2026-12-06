#!/bin/bash
# run the evaluation in the background; output to data/matchednull/logs/eval_<tag>.txt
cd /home/team07/work/celene
T=$1; shift
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 clsenv/bin/python mg/mn_eval.py "$@" > data/matchednull/logs/eval_$T.txt.tmp 2>&1; mv data/matchednull/logs/eval_$T.txt.tmp data/matchednull/logs/eval_$T.txt
