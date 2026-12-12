#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=3 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_bus11_815439.json ]]; do sleep 15; done
for seed in 692381 168537; do
    out="fusion_bussend11_${seed}"
    if [[ ! -s "run/${out}.json" ]]; then
        python bussend11_src/bus_feedback_trial.py --send-test --n 144 --steps 3000 --seed "$seed" --out "$out"
    fi
done
