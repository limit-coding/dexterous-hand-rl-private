#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export PYTHONPATH="$PWD/landmark26_src:$PWD/rate23_src:$PWD/fingermat20_src:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=0
if [[ ! -s run/fusion_landmark26_smoke.json ]]; then
    python landmark26_src/trial.py --seed 683251 --n 30 --steps 650 --out fusion_landmark26_smoke
fi
export CUDA_VISIBLE_DEVICES=5
while [[ ! -s run/fusion_ratecross25_B_audit.json ]]; do sleep 25; done
for spec in '148362 A' '762491 B'; do
    read -r seed label <<< "$spec"
    out="fusion_landmark26_$label"
    if [[ ! -s "run/$out.json" ]]; then
        python landmark26_src/trial.py --seed "$seed" --n 576 --steps 3000 --out "$out"
    fi
    python scanend16_src/palm_success_poses.py "run/$out.json" --conditions randomized_hand
    python landmark26_src/verify.py "run/$out.json"
done
