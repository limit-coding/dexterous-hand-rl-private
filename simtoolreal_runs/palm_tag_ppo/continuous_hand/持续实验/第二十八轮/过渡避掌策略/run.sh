#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export PYTHONPATH="$PWD/uneven27_src:$PWD/guardlong24_src:$PWD/rate23_src:$PWD/fingermat20_src:$PWD/clearppo15_src:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=2
if [[ ! -s run/fusion_guardmaterial28_smoke.json ]]; then
    python guardmaterial28_src/guard_fingers.py --seed 183456 --n 6 --steps 400 --manifest smoke.json --out fusion_guardmaterial28_smoke
fi
export CUDA_VISIBLE_DEVICES=5
while [[ ! -s guardlong24_src/frozen.json || ! -s run/fusion_uneven27_B_successful_poses.npz ]]; do sleep 20; done
for spec in '497612 A' '821374 B'; do
    read -r seed label <<< "$spec"
    out=fusion_guardmaterial28_$label
    if [[ ! -s run/$out.json ]]; then
        python guardmaterial28_src/guard_fingers.py --seed "$seed" --n 128 --steps 3000 --manifest frozen.json --out "$out"
    fi
    python fixturelong20_src/gates.py "run/$out.json"
    python scanend16_src/palm_success_poses.py "run/$out.json" --conditions reference_scan continued_scan guard_scan
done
