#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 GMH15_PAD_SEPARATE=1
export SPIN_CONFIG=~/simtoolreal-gmh15-3090/stable60_v2/run/runs/00_GMH15CubeV2_measured7_s0/config.yaml
export GMH15_PAD_ASSETS=/tmp/lc_gmh15/code/assets/gmh15
export PYTHONPATH="$PWD/spawn18_src:$PWD/clearppo15_src:$PWD/padppo15_src:$PWD/scanpad15_src:$PWD/padmodel14_src:$PWD/slowcycle13_src:$PWD/residualppo13_src:$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_centerppo17_397618.json || ! -s run/fusion_spawnfixture18_air_3090_probe_verified.json ]]; do sleep 25; done
prefix=fusion_spawnppo18
entry=spawn18_src/train_at_fixture.py
for i in 1 2; do
    out="${prefix}_smoke_${i}"
    if [[ ! -s "run/$out.json" ]]; then
        python "$entry" --prefix "${prefix}_smoke" --mode fit --iteration "$i" --seed "$((846212+i))" --n 12 --steps 150 --out "$out"
    fi
done
for i in $(seq 1 12); do
    out="${prefix}_train_${i}"
    if [[ ! -s "run/$out.json" ]]; then
        steps=500
        if ((i>4)); then steps=1000; fi
        python "$entry" --prefix "$prefix" --mode fit --iteration "$i" --seed "$((513471+193*i))" --n 160 --steps "$steps" --out "$out"
    fi
done
if [[ ! -s run/${prefix}_select.json ]]; then
    python "$entry" --prefix "$prefix" --mode select --seed 376821 --n 112 --steps 1000 --out "${prefix}_select"
fi
for seed in 618734 285641; do
    out="${prefix}_${seed}"
    if [[ ! -s "run/$out.json" ]]; then
        python "$entry" --mode validate --seed "$seed" --n 160 --steps 3000 --prefix "$prefix" --out "$out"
    fi
    names=$(python -c 'import json,sys;print(" ".join(r["condition"] for r in json.load(open(sys.argv[1]))["rows"]))' "run/$out.json")
    python scanend16_src/palm_success_poses.py "run/$out.json" --conditions $names
done
