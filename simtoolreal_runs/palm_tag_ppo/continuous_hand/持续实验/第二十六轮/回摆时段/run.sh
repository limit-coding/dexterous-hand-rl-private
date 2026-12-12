#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export PYTHONPATH="$PWD/localrate26_src:$PWD/rate23_src:$PWD/fingermat20_src:$PYTHONPATH"
export CUDA_VISIBLE_DEVICES=0
if [[ ! -s run/fusion_localrate26_smoke.json ]]; then
    python localrate26_src/local_rate.py --seed 837291 --n 6 --steps 650 --out fusion_localrate26_smoke
fi
export CUDA_VISIBLE_DEVICES=3
while [[ ! -s run/fusion_padtrain22_354981_successful_poses.npz ]]; do sleep 25; done
for spec in '275913 A' '689174 B'; do
    read -r seed label <<< "$spec"
    out="fusion_localrate26_$label"
    if [[ ! -s "run/$out.json" ]]; then
        python localrate26_src/local_rate.py --seed "$seed" --n 128 --steps 3000 --out "$out"
    fi
    python fixturelong20_src/gates.py "run/$out.json"
    python rate23_src/late.py "run/$out.json"
    python scanend16_src/palm_success_poses.py "run/$out.json" --conditions rate100_original rate100_target rate100_opposite rate110_original rate110_target rate110_opposite
done
