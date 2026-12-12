#!/usr/bin/env bash
set -e
source a800_env.sh
export CUDA_VISIBLE_DEVICES=5 GMH15_PAD_SEPARATE=1 OPENBLAS_NUM_THREADS=1 GMH15_PAD_ASSETS="$spin_root/physics/assets/gmh15"
export PYTHONPATH="$PWD/slow21_src:$PWD/spawn18_src:$PWD/fixture17_src:$PWD/padmaterial16_src:$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_spawnfixture18_longA_successful_poses.npz ]]; do sleep 20; done
for spec in '264385 12 210 smoke' '695314 160 3000 fit' '381645 128 3000 A' '942761 128 3000 B'; do
    read -r seed n steps label <<< "$spec"
    out="fusion_slow21_$label"
    if [[ ! -s "run/$out.json" ]]; then
        python slow21_src/record.py --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
    if [[ $steps == 3000 && ! -s "run/${out}_examples.npz" ]]; then
        python slow21_src/labels.py "run/$out"
    fi
done
