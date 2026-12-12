#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export PYTHONPATH="$PWD/orient28_src:$PWD/rate23_src:$PWD/fingermat20_src:$PYTHONPATH"
python orient28_src/build.py
export CUDA_VISIBLE_DEVICES=1
for spec in '498315 6 650 smoke' '589173 128 3000 A' '817569 128 3000 B'; do
    read -r seed n steps label <<< "$spec"
    out=fusion_orient28_$label
    if [[ ! -s run/$out.json ]]; then
        python orient28_src/experiment.py --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
    if [[ $steps == 3000 ]]; then
        python orient28_src/gates.py "run/$out.json"
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions nominal tilt1 tilt2
    fi
done
