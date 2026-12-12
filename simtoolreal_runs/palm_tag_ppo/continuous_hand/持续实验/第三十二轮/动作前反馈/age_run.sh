#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=5
export PYTHONPATH="$PWD/sense32_src:$PWD/friction31_src:$PWD/guardmaterial28_src:$PWD/uneven27_src:$PWD/guardlong24_src:$PWD/clearppo15_src:$PWD/rate23_src:$PWD/fingermat20_src:$PYTHONPATH"
while [[ ! -s run/fusion_supportmix30_B_off_gates.json ]]; do sleep 15; done
for spec in '618592 C' '409387 D'; do
    read -r seed lab <<< "$spec"
    out=fusion_agesense32_$lab
    if [[ ! -s run/$out.json ]]; then python sense32_src/capture.py --n 64 --steps 1500 --seed "$seed" --out "$out"; fi
    python sense32_src/label.py "run/$out"
done
