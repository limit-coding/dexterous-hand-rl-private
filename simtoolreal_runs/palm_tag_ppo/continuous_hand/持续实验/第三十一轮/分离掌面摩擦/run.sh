#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=2
export PYTHONPATH="$PWD/friction31_src:$PWD/guardmaterial28_src:$PWD/uneven27_src:$PWD/guardlong24_src:$PWD/clearppo15_src:$PWD/rate23_src:$PWD/fingermat20_src:$PYTHONPATH"
python friction31_src/build.py
for spec in '375628 12 650 smoke' '569381 128 3000 A' '739214 128 3000 B'; do
    read -r seed n steps lab <<< "$spec"
    out=fusion_friction31_$lab
    if [[ ! -s run/$out.json ]]; then
        python friction31_src/trial.py --n "$n" --steps "$steps" --seed "$seed" --out "$out"
    fi
    if [[ $steps == 3000 ]]; then
        python fixturelong20_src/gates.py "run/$out.json"
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions stock dual_normal normal_only unsupported
    fi
done
