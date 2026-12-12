#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 GMH15_PAD_SEPARATE=1
export SPIN_CONFIG=~/simtoolreal-gmh15-3090/stable60_v2/run/runs/00_GMH15CubeV2_measured7_s0/config.yaml
export GMH15_PAD_ASSETS=/tmp/lc_gmh15/code/assets/gmh15
export PYTHONPATH="$PWD/center17_src:$PWD/clearppo15_src:$PWD/padppo15_src:$PWD/scanpad15_src:$PWD/padmodel14_src:$PWD/slowcycle13_src:$PWD/residualppo13_src:$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_padrisk16_416732.json ]]; do sleep 25; done
prefix=fusion_centerppo17
entry=center17_src/pad_center_ppo.py
for i in 1 2; do
    out="${prefix}_smoke_${i}"
    if [[ ! -s "run/$out.json" ]]; then
        python "$entry" --prefix "${prefix}_smoke" --mode fit --iteration "$i" --seed "$((291376+i))" --n 8 --steps 150 --out "$out"
    fi
done
for i in $(seq 1 12); do
    out="${prefix}_train_${i}"
    if [[ ! -s "run/$out.json" ]]; then
        steps=500
        if ((i>4)); then steps=1000; fi
        python "$entry" --prefix "$prefix" --mode fit --iteration "$i" --seed "$((814625+179*i))" --n 160 --steps "$steps" --out "$out"
    fi
done
if [[ ! -s run/${prefix}_select.json ]]; then
    python "$entry" --prefix "$prefix" --mode select --seed 651284 --n 112 --steps 1000 --out "${prefix}_select"
fi
while [[ ! -s run/fusion_clearppo15_select.json ]]; do sleep 25; done
for seed in 864173 397618; do
    out="${prefix}_${seed}"
    if [[ ! -s "run/$out.json" ]]; then
        python center17_src/compare_center_ppo.py --seed "$seed" --n 160 --out "$out"
    fi
    python palm_success_poses.py "run/$out.json" --conditions parent_sync parent_scan clearance_sync clearance_scan center_sync center_scan
done
