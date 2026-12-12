#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=5
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
for seed in 786431 427519; do
    out="fusion_fixture10_${seed}"
    if [[ ! -s "run/${out}.json" ]]; then
        python fixture_print9_src/print_fixture_trial.py --seed "$seed" --n 240 --out "$out"
    fi
done
