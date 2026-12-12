#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=5 OPENBLAS_NUM_THREADS=1 GMH15_PAD_SEPARATE=1
export SPIN_CONFIG=~/simtoolreal-gmh15-3090/stable60_v2/run/runs/00_GMH15CubeV2_measured7_s0/config.yaml
export GMH15_PAD_ASSETS=/tmp/lc_gmh15/code/assets/gmh15
export PYTHONPATH="$PWD/padppo15_src:$PWD/scanpad15_src:$PWD/padmodel14_src:$PWD/slowcycle13_src:$PWD/residualppo13_src:$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_padobserver14_629473.json ]]; do sleep 20; done
for spec in '826543 5 210' '192867 144 3000' '845273 144 3000'; do
    read -r seed n steps <<< "$spec"
    out="fusion_padppo15_$seed"
    if [[ ! -s "run/$out.json" ]]; then
        python padppo15_src/pad_ppo_transfer.py --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
done
