#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=6
export PYTHONPATH="$PWD/vectorppo25_src:$PWD/padtrain22_src:$PWD/fingermat20_src:$PWD/clearppo15_src:$PYTHONPATH"
while [[ ! -s run/fusion_vectorppo25_387195_successful_poses.npz ]]; do sleep 30; done
for spec in '1 8 210 741285 smoke' '4 96 3000 176248 A' '4 96 3000 598713 B'; do
    read -r it n steps seed label <<< "$spec"
    prefix=fusion_vectorppo25
    if [[ "$label" == smoke ]]; then prefix=fusion_vectorppo25_smoke; fi
    out="fusion_frame25_$label"
    if [[ ! -s "run/$out.json" ]]; then
        python vectorppo25_src/frame_trial.py --final-iteration "$it" --n "$n" --steps "$steps" --seed "$seed" --prefix "$prefix" --out "$out"
    fi
    if [[ "$label" != smoke ]]; then
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions pad50_magnitude pad50_direction pad50_plus15 pad50_minus15
    fi
done
