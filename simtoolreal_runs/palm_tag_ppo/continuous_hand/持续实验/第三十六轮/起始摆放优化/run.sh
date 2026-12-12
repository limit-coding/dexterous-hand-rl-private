#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=5
export PYTHONPATH="$PWD/fixtureopt36_src:$PWD/ageppo33_src:$PWD/highmu32_src:$PWD/friction31_src:$PWD/guardmaterial28_src:$PWD/uneven27_src:$PWD/guardlong24_src:$PWD/clearppo15_src:$PWD/rate23_src:$PWD/fingermat20_src:$PYTHONPATH"
for spec in '372165 12 650 smoke' '984317 128 3000 A' '643285 128 3000 B'; do
    read -r seed n steps lab <<< "$spec"
    out=fusion_fixtureopt36_$lab
    if [[ ! -s run/$out.json ]]; then python fixtureopt36_src/trial.py --n "$n" --steps "$steps" --seed "$seed" --out "$out"; fi
    if [[ $steps == 3000 ]]; then
        python fixturelong20_src/gates.py "run/$out.json"
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions original x y xy
        python friction31_src/ground_check.py "run/$out.json"
    fi
done
