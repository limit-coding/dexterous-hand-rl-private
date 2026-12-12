#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export PYTHONPATH="$PWD/slip21_src:$PWD/fingermat20_src:$PYTHONPATH"
for spec in '921468 4 smoke' '528431 64 A' '793265 64 B'; do
    read -r seed n name <<< "$spec"
    out="fusion_slip21_$name"
    if [[ $name != smoke ]]; then
        while [[ ! -s run/fusion_padsweep20_B_successful_poses.npz ]]; do sleep 20; done
    fi
    if [[ ! -s run/$out.json ]]; then
        python slip21_src/capture.py --n "$n" --seed "$seed" --out "$out"
    fi
done
