#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=5
export PYTHONPATH="$PWD/ratecross25_src:$PWD/rate23_src:$PWD/fingermat20_src:$PYTHONPATH"
while [[ ! -s run/fusion_vector23_fit_past2.npz ]]; do sleep 25; done
for spec in '591826 A' '324785 B'; do
    read -r seed label <<< "$spec"
    out="fusion_ratecross25_$label"
    if [[ ! -s "run/$out.json" ]]; then
        python ratecross25_src/cross.py --n 96 --steps 3000 --seed "$seed" --out "$out"
    fi
    python ratecross25_src/audit.py "$label"
done
