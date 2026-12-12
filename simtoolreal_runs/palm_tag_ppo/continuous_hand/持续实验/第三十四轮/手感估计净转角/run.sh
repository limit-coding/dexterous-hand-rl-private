#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/sense29_src:$PWD/uneven27_src:$PWD/rate23_src:$PWD/fingermat20_src:$PYTHONPATH"
for spec in '824639 C' '573961 D'; do
    read -r seed lab <<< "$spec"
    out=fusion_earlyangle34_$lab
    if [[ ! -s run/$out.json ]]; then
        python sense29_src/observe.py --seed "$seed" --n 128 --steps 650 --out "$out"
    fi
done
