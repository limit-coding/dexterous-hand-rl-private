#!/usr/bin/env bash
set -eu
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=3 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_lead11_928541.json ]]; do sleep 15; done
for seed in 642971 815439; do
    out="fusion_bus11_${seed}"
    if [[ ! -s "run/${out}.json" ]]; then
        python bus11_src/bus_feedback_trial.py --seed "$seed" --n 160 --steps 3000 --out "$out"
    fi
done
