#!/usr/bin/env bash
set -e
source a800_env.sh
export CUDA_VISIBLE_DEVICES=4 GMH15_PAD_SEPARATE=1 OPENBLAS_NUM_THREADS=1 GMH15_PAD_ASSETS="$spin_root/physics/assets/gmh15"
export PYTHONPATH="$PWD/late21_src:$PWD/spawn18_src:$PWD/fixture17_src:$PWD/padmaterial16_src:$PWD:${PYTHONPATH:-}"
for variant in continued window; do
    prefix="fusion_late21_smoke_$variant"
    if [[ ! -s run/$prefix.json ]]; then
        python late21_src/late_training.py --mode fit --variant "$variant" --prefix "$prefix" --iteration 1 --seed 578346 --n 12 --steps 450 --out "$prefix"
    fi
done
while [[ ! -s run/fusion_ring19_B.json ]]; do sleep 25; done
for i in $(seq 1 8); do
    for variant in continued window; do
        prefix="fusion_late21_$variant"
        out="${prefix}_train_$i"
        if [[ ! -s run/$out.json ]]; then
            python late21_src/late_training.py --mode fit --variant "$variant" --prefix "$prefix" --iteration "$i" --seed "$((857341+197*i))" --n 128 --steps 1000 --out "$out"
        fi
    done
done
for variant in continued window; do
    prefix="fusion_late21_$variant"
    if [[ ! -s run/${prefix}_select.json ]]; then
        python late21_src/late_training.py --mode select --variant "$variant" --prefix "$prefix" --seed 687321 --n 128 --steps 1000 --out "${prefix}_select"
    fi
done
for seed in 418237 759164; do
    out="fusion_late21_$seed"
    if [[ ! -s run/$out.json ]]; then
        python late21_src/late_training.py --mode validate --variant compare --prefix fusion_late21 --seed "$seed" --n 160 --steps 3000 --out "$out"
    fi
    python padmaterial16_src/palm_success_poses.py "run/$out.json" --conditions warm_scan continued_scan window_scan
done
