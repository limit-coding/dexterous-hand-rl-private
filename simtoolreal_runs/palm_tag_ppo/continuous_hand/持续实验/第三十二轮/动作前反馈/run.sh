#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=3
export PYTHONPATH="$PWD/sense32_src:$PWD/friction31_src:$PWD/guardmaterial28_src:$PWD/uneven27_src:$PWD/guardlong24_src:$PWD/clearppo15_src:$PWD/rate23_src:$PWD/fingermat20_src:$PYTHONPATH"
for spec in '137849 8 650 smoke_live' '592147 64 1500 fit' '817394 64 1500 A' '261957 64 1500 B'; do
    read -r seed n steps lab <<< "$spec"
    out=fusion_sense32_$lab
    if [[ ! -s run/${out}.json ]]; then python sense32_src/capture.py --n "$n" --steps "$steps" --seed "$seed" --out "$out"; fi
    python sense32_src/label.py "run/$out"
done
