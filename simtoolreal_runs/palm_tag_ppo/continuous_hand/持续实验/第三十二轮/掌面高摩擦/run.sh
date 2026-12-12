#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$PWD/highmu32_src:$PWD/friction31_src:$PWD/guardmaterial28_src:$PWD/uneven27_src:$PWD/guardlong24_src:$PWD/clearppo15_src:$PWD/rate23_src:$PWD/fingermat20_src:$PYTHONPATH"
python highmu32_src/build.py
python highmu32_src/calibrate.py
for spec in '285147 12 650 smoke' '483296 80 3000 A' '947531 80 3000 B'; do
    read -r seed n steps lab <<< "$spec"
    out=fusion_highmu32_$lab
    if [[ ! -s run/$out.json ]]; then python highmu32_src/trial.py --seed "$seed" --steps "$steps" --n "$n" --out "$out"; fi
    if [[ $steps == 3000 ]]; then
        python fixturelong20_src/gates.py "run/$out.json"
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions nominal zero both080 both120
        python friction31_src/ground_check.py "run/$out.json"
    fi
done
