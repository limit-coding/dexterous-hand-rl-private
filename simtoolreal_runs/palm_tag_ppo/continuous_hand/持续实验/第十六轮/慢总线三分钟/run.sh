#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=6 OPENBLAS_NUM_THREADS=1 GMH15_PAD_SEPARATE=1
export SPIN_CONFIG=~/simtoolreal-gmh15-3090/stable60_v2/run/runs/00_GMH15CubeV2_measured7_s0/config.yaml
export GMH15_PAD_ASSETS=/tmp/lc_gmh15/code/assets/gmh15
export PYTHONPATH="$PWD/scanend16_src:$PWD/padppo15_src:$PWD/scanpad15_src:$PWD/padmodel14_src:$PWD/slowcycle13_src:$PWD/residualppo13_src:$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_padsupport15_481376.json ]]; do sleep 25; done
for spec in 'sample 352981 .5 6 210' 'tightA 675294 .5 128 9000' 'wideA 389542 3 128 9000' 'tightB 946823 .5 128 9000' 'wideB 537816 3 128 9000'; do
    read -r label seed radius n steps <<< "$spec"
    out="fusion_scanend16_$label"
    if [[ ! -s "run/$out.json" ]]; then
        python scanend16_src/scan_ppo_endurance.py --seed "$seed" --n "$n" --steps "$steps" --radius-mm "$radius" --out "$out"
    fi
done
