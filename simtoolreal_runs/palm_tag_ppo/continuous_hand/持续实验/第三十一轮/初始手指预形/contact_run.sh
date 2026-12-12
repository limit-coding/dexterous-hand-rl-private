#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=3
export PYTHONPATH="$PWD/preshape31_src:$PWD/guardmaterial28_src:$PWD/uneven27_src:$PWD/guardlong24_src:$PWD/clearppo15_src:$PWD/rate23_src:$PWD/fingermat20_src:$PYTHONPATH"
while [[ ! -s run/fusion_window31_B_successful_poses.npz ]]; do sleep 20; done
for spec in '417926 A' '281504 B'; do
    read -r seed lab <<< "$spec"
    out=fusion_gripread31_$lab
    if [[ ! -s run/$out.json ]]; then
        python preshape31_src/contacts.py --seed "$seed" --n 96 --steps 650 --out "$out"
    fi
done
