#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=2
export PYTHONPATH="$PWD/longfric32_src:$PWD/friction31_src:$PWD/guardmaterial28_src:$PWD/uneven27_src:$PWD/guardlong24_src:$PWD/clearppo15_src:$PWD/rate23_src:$PWD/fingermat20_src:$PYTHONPATH"
for spec in '379548 A' '695821 B'; do
    read -r seed lab <<< "$spec"
    out=fusion_longfric32_$lab
    if [[ ! -s run/$out.json ]]; then python longfric32_src/run_long.py --seed "$seed" --out "$out"; fi
    python scanend16_src/palm_success_poses.py "run/$out.json" --conditions stock dual_normal normal_only unsupported
done
