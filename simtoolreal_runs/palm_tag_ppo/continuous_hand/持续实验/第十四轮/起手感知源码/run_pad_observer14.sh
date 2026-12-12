#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=5 OPENBLAS_NUM_THREADS=1
export SPIN_CONFIG=~/simtoolreal-gmh15-3090/stable60_v2/run/runs/00_GMH15CubeV2_measured7_s0/config.yaml
export GMH15_PAD_ASSETS=/tmp/lc_gmh15/code/assets/gmh15 GMH15_PAD_SEPARATE=1
export PYTHONPATH="$PWD/padobserver14_src:$PWD/padmodel14_src:$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_padmodel14_1_763419.json ]]; do sleep 20; done
for seed in 459218 817635 629473; do
    out="fusion_padobserver14_$seed"
    if [[ ! -s "run/$out.json" ]]; then
        python padobserver14_src/pad_start_observer.py --seed "$seed" --out "$out"
    fi
done
