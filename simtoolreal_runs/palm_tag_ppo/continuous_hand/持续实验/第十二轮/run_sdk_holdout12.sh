#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=6 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_palmtrain12_489651.json ]]; do sleep 20; done
for item in '376519 8 160' '428637 144 3000' '764285 144 3000'; do
    read -r seed n steps <<< "$item"
    out="fusion_sdkholdout12_$seed"
    if [[ ! -s "run/$out.json" ]]; then
        python sdkholdout12_src/heldout_sdk_loop.py --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
done
