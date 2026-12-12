#!/usr/bin/env bash
set -e
source a800_env.sh
export CUDA_VISIBLE_DEVICES=5 GMH15_PAD_SEPARATE=1 OPENBLAS_NUM_THREADS=1 GMH15_PAD_ASSETS="$spin_root/physics/assets/gmh15"
export PYTHONPATH="$PWD/guard23_src:$PWD/late21_src:$PWD/spawn18_src:$PWD/fixture17_src:$PWD/padmaterial16_src:$PWD:$PYTHONPATH"
entry=guard23_src/guard.py
if [[ ! -s run/fusion_guard23_smoke.json ]]; then
    python "$entry" --mode fit --arm guard --prefix fusion_guard23_smoke --iteration 1 --seed 587943 --n 16 --steps 550 --out fusion_guard23_smoke
fi
while [[ ! -s run/fusion_slow21_B_examples.npz ]]; do sleep 20; done
prefix=fusion_guard23_guard
for i in $(seq 1 8); do
    if [[ ! -s "run/${prefix}_train_$i.json" ]]; then
        python "$entry" --mode fit --arm guard --prefix "$prefix" --iteration "$i" --seed "$((857341+197*i))" --n 128 --steps 1000 --out "${prefix}_train_$i"
    fi
done
for arm in guard continued; do
    weights=fusion_guard23_guard
    if [[ $arm == continued ]]; then weights=fusion_late21_continued; fi
    while [[ ! -s "run/${weights}_train_8.json" ]]; do sleep 20; done
    if [[ ! -s "run/fusion_guard23_${arm}_select.json" ]]; then
        python "$entry" --mode select --arm "$arm" --prefix "$weights" --seed 516842 --n 128 --steps 1000 --out "fusion_guard23_${arm}_select"
    fi
done
for seed in 243817 984165; do
    out="fusion_guard23_$seed"
    if [[ ! -s "run/$out.json" ]]; then
        python "$entry" --mode validate --arm compare --prefix fusion_guard23 --seed "$seed" --n 160 --steps 3000 --out "$out"
    fi
    python padmaterial16_src/palm_success_poses.py "run/$out.json" --conditions reference_scan continued_scan guard_scan
done
