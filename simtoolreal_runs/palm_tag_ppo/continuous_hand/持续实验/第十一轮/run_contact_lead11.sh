#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=3 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_encoder10_751934.json ]]; do sleep 15; done
for seed in 417369 928541; do
    if [[ ! -s run/fusion_lead11_${seed}.json ]]; then
        python contact11_src/contact_lead_trial.py --seed "$seed" --n 180 --radius-mm .5 --out "fusion_lead11_${seed}"
    fi
done
