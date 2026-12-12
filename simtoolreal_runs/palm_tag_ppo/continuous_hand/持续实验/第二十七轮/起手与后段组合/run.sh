#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export PYTHONPATH="$PWD/switch27_src:$PWD/landmark26_src:$PWD/rate23_src:$PWD/fingermat20_src:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=0
if [[ ! -s run/fusion_switch27_smoke.json ]]; then
    python switch27_src/switch.py --seed 479263 --n 24 --steps 650 --out fusion_switch27_smoke
fi
export CUDA_VISIBLE_DEVICES=3
while [[ ! -s run/fusion_localrate26_B_successful_poses.npz ]]; do sleep 20; done
for spec in '387651 A' '945217 B'; do
    read -r seed lab <<< "$spec"
    out="fusion_switch27_$lab"
    if [[ ! -s "run/$out.json" ]]; then
        python switch27_src/switch.py --seed "$seed" --n 384 --steps 3000 --out "$out"
    fi
    python fixturelong20_src/gates.py "run/$out.json"
    python rate23_src/late.py "run/$out.json"
    python scanend16_src/palm_success_poses.py "run/$out.json" --conditions early_warm early_constant
done
