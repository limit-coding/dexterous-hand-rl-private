#!/usr/bin/env bash
set -e
source a800_env.sh
export CUDA_VISIBLE_DEVICES=4 GMH15_PAD_SEPARATE=1 OPENBLAS_NUM_THREADS=1 GMH15_PAD_ASSETS="$spin_root/physics/assets/gmh15"
export PYTHONPATH="$PWD/ring19_src:$PWD/spawn18_src:$PWD/fixture17_src:$PWD/padmaterial16_src:$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_padmaterial16_319784.json ]]; do sleep 20; done
for spec in '854716 48 210 smoke' '431587 512 3000 A' '987452 512 3000 B'; do
    read -r seed n steps label <<< "$spec"
    out="fusion_ring19_$label"
    if [[ ! -s "run/$out.json" ]]; then
        python ring19_src/ring_trial.py --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
done
