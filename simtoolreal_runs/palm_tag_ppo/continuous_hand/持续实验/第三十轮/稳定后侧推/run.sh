#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=3
export PYTHONPATH="$PWD/pulse30_src:$PWD/guardmaterial28_src:$PWD/uneven27_src:$PWD/guardlong24_src:$PWD/clearppo15_src:$PWD/rate23_src:$PWD/fingermat20_src:$PYTHONPATH"
if [[ ! -s run/fusion_pulse30_calibration.json ]]; then python pulse30_src/calibrate.py; fi
for spec in '329167 24 650 smoke' '426139 384 3000 A' '983217 384 3000 B'; do
    read -r seed n steps lab <<< "$spec"
    out=fusion_pulse30_$lab
    if [[ $steps == 3000 ]]; then
        while [[ ! -s run/fusion_gate29_B_successful_poses.npz ]]; do sleep 20; done
    fi
    if [[ ! -s run/$out.json ]]; then
        python pulse30_src/trial.py --n "$n" --seed "$seed" --steps "$steps" --out "$out"
    fi
    if [[ $steps == 3000 ]]; then
        python fixturelong20_src/gates.py "run/$out.json"
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions all
    fi
done
