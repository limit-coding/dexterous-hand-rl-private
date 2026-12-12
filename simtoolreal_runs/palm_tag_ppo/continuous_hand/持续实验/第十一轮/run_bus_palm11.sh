#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=6 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_endurance10_trace.npz || ! -s run/fusion_bus11_642971.json ]]; do sleep 20; done
for seed in 287946 751368; do
    out="fusion_buspalm11_${seed}"
    if [[ ! -s "run/${out}.json" ]]; then
        python buspalm11_src/bus_feedback_trial.py --palm --steps 3000 --n 160 --radius-mm .5 --seed "$seed" --out "$out"
    fi
done
