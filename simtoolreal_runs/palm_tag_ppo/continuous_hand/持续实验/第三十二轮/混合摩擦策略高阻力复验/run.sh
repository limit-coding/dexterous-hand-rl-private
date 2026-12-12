#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=3
export PYTHONPATH="$PWD/transfer32_src:$PWD/highmu32_src:$PWD/friction31_src:$PWD/guardwidth28_src:$PWD/uneven27_src:$PWD/fingermat20_src:$PWD/clearppo15_src:$PYTHONPATH"
python transfer32_src/build.py
while [[ ! -s run/fusion_sense32_B_pairs.npz ]]; do sleep 15; done
for spec in '753196 12 650 smoke' '593862 96 3000 A' '284671 96 3000 B'; do
    read -r seed n steps lab <<< "$spec"
    out=fusion_transfer32_$lab
    if [[ ! -s run/$out.json ]]; then python transfer32_src/validate.py --seed "$seed" --n "$n" --steps "$steps" --out "$out"; fi
    if [[ $steps == 3000 ]]; then
        python fixturelong20_src/gates.py "run/$out.json"
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions reference normal mixed
        python friction31_src/ground_check.py "run/$out.json"
        python highmu32_src/still.py "run/$out"
    fi
done
