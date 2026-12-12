#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export PYTHONPATH="$PWD/uneven27_src:$PWD/rate23_src:$PWD/fingermat20_src:$PYTHONPATH"
python uneven27_src/build.py
export CUDA_VISIBLE_DEVICES=0
if [[ ! -s run/fusion_uneven27_smoke.json ]]; then
    python uneven27_src/experiment.py --n 6 --steps 650 --seed 841752 --out fusion_uneven27_smoke
fi
export CUDA_VISIBLE_DEVICES=5
while [[ ! -s run/fusion_landmark26_B_verified.json ]]; do sleep 25; done
for spec in '428176 A' '795134 B'; do
    read -r seed label <<< "$spec"
    out="fusion_uneven27_$label"
    if [[ ! -s "run/$out.json" ]]; then
        python uneven27_src/experiment.py --seed "$seed" --n 128 --steps 3000 --out "$out"
    fi
    python fixturelong20_src/gates.py "run/$out.json"
    python scanend16_src/palm_success_poses.py "run/$out.json" --conditions uniform thumb_low_ring_high thumb_high_ring_low both_low both_high
done
