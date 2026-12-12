#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=5
export PYTHONPATH="$PWD/observer23_src:$PWD/fingermat20_src:$PYTHONPATH"
for spec in '692851 6 210 smoke' '869342 96 3000 fit'; do
    read -r seed n steps label <<< "$spec"
    out="fusion_vector23_$label"
    if [[ $label == fit ]]; then
        while [[ ! -s run/fusion_observer23_B_past2.npz ]]; do sleep 20; done
    fi
    if [[ ! -s "run/$out.json" ]]; then
        python observer23_src/observe.py --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
    if [[ ! -s "run/${out}_past2.npz" ]]; then python observer23_src/prepare.py "run/$out"; fi
done
