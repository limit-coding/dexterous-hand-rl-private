#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=5 OPENBLAS_NUM_THREADS=1 GMH15_PAD_SEPARATE=1
export SPIN_CONFIG=~/simtoolreal-gmh15-3090/stable60_v2/run/runs/00_GMH15CubeV2_measured7_s0/config.yaml
export GMH15_PAD_ASSETS=/tmp/lc_gmh15/code/assets/gmh15 GMH15_SUPPORT_SCENE="$PWD/support20_src/reference_scene.xml"
export PYTHONPATH="$PWD/support20_src:$PWD/spawn18_src:$PWD/clearppo15_src:$PWD/padppo15_src:$PWD/scanpad15_src:$PWD/padmodel14_src:$PWD/slowcycle13_src:$PWD/residualppo13_src:$PWD:${PYTHONPATH:-}"
prefix=fusion_support20
entry=support20_src/train_support.py
if [[ ! -x support20_src/geometry_env/bin/python ]]; then
    uv venv --python python3.11 support20_src/geometry_env
    uv pip install --python support20_src/geometry_env/bin/python mujoco==3.17.0 numpy==2.4.6
fi
support20_src/geometry_env/bin/python support20_src/support_geometry.py support20_src/reference.npz
for i in 1 2; do
    out="${prefix}_smoke_$i"
    if [[ ! -s "run/$out.json" ]]; then
        python "$entry" --mode fit --prefix "${prefix}_smoke" --iteration "$i" --seed "$((846212+i))" --n 12 --steps 150 --out "$out"
    fi
done
for i in $(seq 1 12); do
    out="${prefix}_train_$i"
    if [[ ! -s "run/$out.json" ]]; then
        steps=500
        if ((i>4)); then steps=1000; fi
        python "$entry" --mode fit --prefix "$prefix" --iteration "$i" --seed "$((513471+193*i))" --n 160 --steps "$steps" --out "$out"
    fi
done
if [[ ! -s run/${prefix}_select.json ]]; then
    python "$entry" --mode select --prefix "$prefix" --seed 376821 --n 112 --steps 1000 --out "${prefix}_select"
fi
for seed in 958471 284963; do
    out="${prefix}_$seed"
    if [[ ! -s "run/$out.json" ]]; then
        python "$entry" --mode validate --prefix "$prefix" --seed "$seed" --n 160 --steps 3000 --out "$out"
    fi
    python scanend16_src/palm_success_poses.py "run/$out.json" --conditions parent_sync parent_scan base_sync base_scan support_sync support_scan
done
