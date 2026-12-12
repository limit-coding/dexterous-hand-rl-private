#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/rate23_src:$PWD/fingermat20_src:$PYTHONPATH"
for spec in '257346 6 650 smoke' '591826 96 3000 A' '324785 96 3000 B'; do
    read -r seed n steps label <<< "$spec"
    out="fusion_rate23_$label"
    if [[ $label != smoke ]]; then
        while [[ ! -s run/fusion_fixturelong20_B_successful_poses.npz ]]; do sleep 20; done
    fi
    if [[ ! -s "run/$out.json" ]]; then
        python rate23_src/rates.py --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
    if [[ $steps == 3000 ]]; then
        python fixturelong20_src/gates.py "run/$out.json"
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions pad8_rate100 pad8_rate90 pad8_rate110 pad5_rate100 pad5_rate90 pad5_rate110 pad3_rate100 pad3_rate90 pad3_rate110
    fi
done
