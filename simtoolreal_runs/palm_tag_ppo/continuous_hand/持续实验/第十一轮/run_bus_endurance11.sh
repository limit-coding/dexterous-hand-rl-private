#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_slewentry11_359271.json || ! -s run/fusion_bus11_642971.json ]]; do sleep 15; done
for condition in tight wide; do
    if [[ "$condition" == tight ]]; then seed=362751; radius=.5; else seed=854376; radius=3; fi
    out="fusion_busend11_${condition}"
    if [[ ! -s "run/${out}.json" ]]; then
        python busend11_src/bus_feedback_trial.py --endurance --steps 9000 --seed "$seed" --n 96 --radius-mm "$radius" --out "$out"
    fi
done
