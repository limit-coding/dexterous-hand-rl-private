#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=3
export PYTHONPATH="$PWD/sense29_src:$PWD/uneven27_src:$PWD/rate23_src:$PWD/fingermat20_src:$PYTHONPATH"
for spec in '415627 6 smoke' '639281 192 fit' '381492 128 A' '761438 128 B'; do
    read -r seed n label <<< "$spec"
    out=fusion_sense29_$label
    if [[ ! -s run/$out.json ]]; then
        python sense29_src/observe.py --seed "$seed" --n "$n" --steps 650 --out "$out"
    fi
done
