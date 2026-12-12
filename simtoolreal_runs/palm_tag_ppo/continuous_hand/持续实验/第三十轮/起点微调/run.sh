#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=2
export PYTHONPATH="$PWD/fixture30_src:$PWD/guardmaterial28_src:$PWD/uneven27_src:$PWD/guardlong24_src:$PWD/clearppo15_src:$PWD/rate23_src:$PWD/fingermat20_src:$PYTHONPATH"
while [[ ! -s run/fusion_guardwidth28_B_successful_poses.npz ]]; do sleep 20; done
for spec in '415732 12 650 smoke' '628475 128 3000 A' '379152 128 3000 B'; do
    read -r seed n steps lab <<< "$spec"
    out=fusion_fixture30_$lab
    if [[ ! -s run/$out.json ]]; then
        python fixture30_src/trial.py --n "$n" --seed "$seed" --steps "$steps" --out "$out"
    fi
    if [[ $steps == 3000 ]]; then
        python fixturelong20_src/gates.py "run/$out.json"
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions original selected reverse
    fi
done
