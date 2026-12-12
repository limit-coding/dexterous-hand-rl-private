#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=5 OPENBLAS_NUM_THREADS=1 GMH15_PAD_SEPARATE=1
export GMH15_PAD_ASSETS=/tmp/lc_gmh15/code/assets/gmh15
export SPIN_CONFIG=~/simtoolreal-gmh15-3090/stable60_v2/run/runs/00_GMH15CubeV2_measured7_s0/config.yaml
export PYTHONPATH="$PWD/grid18_src:$PWD/spawn18_src:$PWD/padppo15_src:$PWD/scanpad15_src:$PWD/padmodel14_src:$PWD/slowcycle13_src:$PWD/residualppo13_src:$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_spawnfixture18_longB.json ]]; do sleep 30; done
for row in '903476 3 4 210 smoke' '491723 24 12 1000 A' '739164 24 12 1000 B'; do
    read -r seed positions clocks steps label <<< "$row"
    dest="fusion_spawngrid18_$label"
    if [[ ! -s "run/$dest.json" ]]; then
        python grid18_src/grid.py --seed "$seed" --positions "$positions" --clocks "$clocks" --steps "$steps" --out "$dest"
    fi
done
