#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/camearly35_src:$PWD/sense29_src:$PWD/uneven27_src:$PWD/rate23_src:$PWD/fingermat20_src:$PYTHONPATH"
for spec in '963417 A' '318764 B'; do
    read -r seed lab <<< "$spec"
    out=fusion_camearly35_$lab
    if [[ ! -s run/$out.json ]]; then
        python camearly35_src/capture.py --seed "$seed" --out "$out"
    fi
done
