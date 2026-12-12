#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=3 OPENBLAS_NUM_THREADS=1 GMH15_PAD_SEPARATE=1
export SPIN_CONFIG=~/simtoolreal-gmh15-3090/stable60_v2/run/runs/00_GMH15CubeV2_measured7_s0/config.yaml
export GMH15_PAD_ASSETS=/tmp/lc_gmh15/code/assets/gmh15
export PYTHONPATH="$PWD/scanpad15_src:$PWD/padmodel14_src:$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_residualppo13_857329.json ]]; do sleep 20; done
for spec in '836291 .5 tightA' '382617 3 wideA' '763251 .5 tightB' '526148 3 wideB'; do
    read -r seed radius label <<< "$spec"
    out="fusion_padend15_$label"
    if [[ ! -s "run/$out.json" ]]; then
        python scanpad15_src/quantized_pad_endurance.py --seed "$seed" --radius-mm "$radius" --out "$out"
    fi
done
