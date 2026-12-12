#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=5 OPENBLAS_NUM_THREADS=1 GMH15_PAD_SEPARATE=1
export GMH15_PAD_ASSETS=/tmp/lc_gmh15/code/assets/gmh15
export SPIN_CONFIG=~/simtoolreal-gmh15-3090/stable60_v2/run/runs/00_GMH15CubeV2_measured7_s0/config.yaml
export PYTHONPATH="$PWD/freeend17_src:$PWD/padppo15_src:$PWD/scanpad15_src:$PWD/padmodel14_src:$PWD/slowcycle13_src:$PWD/residualppo13_src:$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_clearppo15_965328.json ]]; do sleep 25; done
for spec in '348591 8 210 sample' '721546 128 9000 A' '498317 128 9000 B'; do
    read -r seed n steps label <<< "$spec"
    out="fusion_freeend17_$label"
    if [[ ! -s "run/$out.json" ]]; then
        python freeend17_src/free_endurance.py --mode validate --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
    if [[ $steps == 9000 ]]; then
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions nominal free_3
    fi
done
