#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 GMH15_PAD_SEPARATE=1
export GMH15_PAD_ASSETS=/tmp/lc_gmh15/code/assets/gmh15
export SPIN_CONFIG=~/simtoolreal-gmh15-3090/stable60_v2/run/runs/00_GMH15CubeV2_measured7_s0/config.yaml
export PYTHONPATH="$PWD/spawn18_src:$PWD/clearppo15_src:$PWD/padppo15_src:$PWD/scanpad15_src:$PWD/padmodel14_src:$PWD/slowcycle13_src:$PWD/residualppo13_src:$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_spawnppo18_285641_successful_poses.npz ]]; do sleep 25; done
for spec in '436715 12 210 smoke' '614839 128 9000 A' '375461 128 9000 B'; do
    read -r seed n steps label <<< "$spec"
    out="fusion_fixturelong20_$label"
    if [[ ! -s "run/$out.json" ]]; then
        python fixturelong20_src/endurance.py --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
    if [[ $steps == 9000 ]]; then
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions parent_scan fixture_scan
    fi
done
