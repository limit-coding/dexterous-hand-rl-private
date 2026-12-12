#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=6 OPENBLAS_NUM_THREADS=1 GMH15_PAD_SEPARATE=1
export SPIN_CONFIG=~/simtoolreal-gmh15-3090/stable60_v2/run/runs/00_GMH15CubeV2_measured7_s0/config.yaml
export GMH15_PAD_ASSETS=/tmp/lc_gmh15/code/assets/gmh15
export PYTHONPATH="$PWD/scanpad15_src:$PWD/padmodel14_src:$PWD/slowcycle13_src:$PWD:${PYTHONPATH:-}"
for spec in '375694 6 210' '684152 144 3000' '927465 144 3000'; do
    read -r seed n steps <<< "$spec"
    out="fusion_scanpad15_$seed"
    if [[ ! -s "run/$out.json" ]]; then
        python scanpad15_src/sequential_pad_loop.py --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
done
