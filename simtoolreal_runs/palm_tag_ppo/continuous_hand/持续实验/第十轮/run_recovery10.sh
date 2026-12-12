#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1
for seed in 592468 741235 397814 265093; do
    out="fusion_recovery10_${seed}"
    if [[ ! -s "run/${out}.json" ]]; then
        python stall_recovery_trial.py --detector fusion_steady_detector8.json --n 1024 --seed "$seed" --out "$out"
    fi
    python stall_recovery_results.py "run/${out}.json"
done
