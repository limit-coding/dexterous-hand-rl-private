#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export PYTHONPATH="$PWD/palmoff29_src:$PWD/guardmaterial28_src:$PWD/uneven27_src:$PWD/guardlong24_src:$PWD/clearppo15_src:$PWD/rate23_src:$PWD/fingermat20_src:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=5
python palmoff29_src/build.py
for spec in '613298 16 650 smoke' '193862 128 3000 A' '538214 128 3000 B'; do
    read -r seed n steps lab <<< "$spec"
    out=fusion_palmoff29_$lab
    if [[ ! -s run/$out.json ]]; then
        python palmoff29_src/trial.py --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
    if [[ $steps == 3000 ]]; then
        python fixturelong20_src/gates.py "run/$out.json"
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions ordinary no_palm_support
    fi
done
