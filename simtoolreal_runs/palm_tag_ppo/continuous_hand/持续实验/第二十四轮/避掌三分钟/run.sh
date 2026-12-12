#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 GMH15_PAD_SEPARATE=1
export GMH15_PAD_ASSETS=/tmp/lc_gmh15/code/assets/gmh15
export SPIN_CONFIG=~/simtoolreal-gmh15-3090/stable60_v2/run/runs/00_GMH15CubeV2_measured7_s0/config.yaml
export PYTHONPATH="$PWD/guardlong24_src:$PWD/spawn18_src:$PWD/clearppo15_src:$PWD/padppo15_src:$PWD/scanpad15_src:$PWD/padmodel14_src:$PWD/slowcycle13_src:$PWD/residualppo13_src:$PWD:$PYTHONPATH"
if [[ ! -s run/fusion_guardlong24_smoke.json ]]; then
    python guardlong24_src/long.py --manifest smoke.json --steps 400 --n 6 --seed 618429 --out fusion_guardlong24_smoke
fi
while [[ ! -s guardlong24_src/frozen.json || ! -s run/fusion_rate23_B_successful_poses.npz ]]; do sleep 30; done
for seed in 968243 473512; do
    out="fusion_guardlong24_$seed"
    if [[ ! -s "run/$out.json" ]]; then
        python guardlong24_src/long.py --manifest frozen.json --steps 9000 --n 128 --seed "$seed" --out "$out"
    fi
    python scanend16_src/palm_success_poses.py "run/$out.json" --conditions reference_scan continued_scan guard_scan
done
