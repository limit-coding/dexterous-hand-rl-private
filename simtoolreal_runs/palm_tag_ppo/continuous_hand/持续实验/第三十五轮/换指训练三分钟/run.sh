#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/longhandoff35_src:$PWD/handoff34_src:$PWD/fricppo31_src:$PWD/friction31_src:$PWD/guardwidth28_src:$PWD/uneven27_src:$PWD/fingermat20_src:$PWD/clearppo15_src:$PYTHONPATH"
for spec in '748361 A' '236948 B'; do
    read -r seed lab <<< "$spec"
    out=fusion_longhandoff35_$lab
    if [[ ! -s run/$out.json ]]; then
        python longhandoff35_src/long_run.py --seed "$seed" --out "$out" --ordinary b00fa1ff2ab4290631008477ea83bc052478eec75d6a88edc4b448887babaa9f --recovery 1288c1a9270f807b27c10c408bdc8c983cac0916c7d98b1112c32200fe4bc22f
    fi
    python scanend16_src/palm_success_poses.py "run/$out.json" --conditions reference ordinary recovery
    python longfric32_src/ground.py "run/$out"
done
