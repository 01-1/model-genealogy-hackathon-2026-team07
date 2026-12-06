#!/bin/bash
# launch the null-student fine-tunes (one process, sequential sources)
cd /home/team07/model-genealogy
export HF_HUB_CACHE=/home/team07/work/celene/hf_cache HF_HOME=/home/team07/work/celene/hf_cache HF_HUB_OFFLINE=0
exec uv run --locked python /home/team07/work/celene/mg/mn_ns.py --sources ${1:-BASE,null_deepseek,null_cohere,null_minimax4,null_gptoss120,null_step5,null_dsv4pro,null_qwen38f,null_glm53f,null_hy4f,null_hy4,beam,large,inkling,muse}
