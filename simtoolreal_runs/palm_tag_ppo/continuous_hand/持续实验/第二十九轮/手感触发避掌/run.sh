#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=3
export PYTHONPATH="$PWD/gate29_src:$PWD/guardmaterial28_src:$PWD/uneven27_src:$PWD/guardlong24_src:$PWD/rate23_src:$PWD/fingermat20_src:$PWD/clearppo15_src:$PYTHONPATH"
for spec in '637941 12 650 smoke' '816395 128 3000 A' '294781 128 3000 B'; do
    read -r seed n steps lab <<< "$spec"
    out=fusion_gate29_$lab
    if [[ ! -s run/$out.json ]]; then
        python gate29_src/gate.py --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
    if [[ $steps == 3000 ]]; then
        python fixturelong20_src/gates.py "run/$out.json"
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions reference always hand yoked
    fi
done
