#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
case "$1" in
    smoke) export CUDA_VISIBLE_DEVICES=1; cases=('468175 8 250');;
    validate)
        export CUDA_VISIBLE_DEVICES=5
        while [[ ! -s run/fusion_cyclepalm13_947152.json ]]; do sleep 20; done
        cases=('418357 144 3000' '763419 144 3000');;
    *) exit 2;;
esac
export OPENBLAS_NUM_THREADS=1
export SPIN_CONFIG=~/simtoolreal-gmh15-3090/stable60_v2/run/runs/00_GMH15CubeV2_measured7_s0/config.yaml
export GMH15_PAD_ASSETS=/tmp/lc_gmh15/code/assets/gmh15
export PYTHONPATH="$PWD/padmodel14_src:$PWD:${PYTHONPATH:-}"
for item in "${cases[@]}"; do
    read -r seed n steps <<< "$item"
    for split in 0 1; do
        export GMH15_PAD_SEPARATE=$split
        out="fusion_padmodel14_${split}_$seed"
        if [[ ! -s "run/$out.json" ]]; then
            python padmodel14_src/pad_feedback_trial.py --seed "$seed" --n "$n" --steps "$steps" --out "$out"
        fi
    done
done
