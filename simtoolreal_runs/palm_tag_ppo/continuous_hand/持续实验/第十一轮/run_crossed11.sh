#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=5 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_supportbus11_153648.json ]]; do sleep 15; done
for seed in 746932 413985; do
    out="fusion_crossed11_${seed}"
    python crossed11_src/bus_feedback_trial.py --cross-clocks --steps 3000 --n 288 --seed "$seed" --out "$out"
    python crossed11_src/crossed_clock_results.py "run/${out}.json"
done
