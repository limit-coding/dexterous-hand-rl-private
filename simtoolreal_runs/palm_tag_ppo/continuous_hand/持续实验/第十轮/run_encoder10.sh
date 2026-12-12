#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=3 OPENBLAS_NUM_THREADS=1
for seed in 386142 751934; do
    out="fusion_encoder10_${seed}"
    if [[ ! -s "run/${out}.json" ]]; then
        python encoder_cadence_trial.py --n 200 --seed "$seed" --radius-mm .5 --out "$out"
    fi
done
