#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=6
export PYTHONPATH="$PWD/touchhandoff35_src:$PWD/ageppo33_src:$PWD/highmu32_src:$PWD/friction31_src:$PWD/guardmaterial28_src:$PWD/uneven27_src:$PWD/guardlong24_src:$PWD/clearppo15_src:$PWD/rate23_src:$PWD/fingermat20_src:$PYTHONPATH"
for spec in '435967 12 650 smoke' '927351 96 3000 A' '467128 96 3000 B'; do
    read -r seed n steps lab <<< "$spec"
    out=fusion_touchhandoff35_$lab
    if [[ ! -s run/$out.json ]]; then
        python touchhandoff35_src/feedback.py --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
    if [[ $steps == 3000 ]]; then
        python fixturelong20_src/gates.py "run/$out.json"
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions own copy other delay
        python friction31_src/ground_check.py "run/$out.json"
        python highmu32_src/still.py "run/$out"
    fi
done
