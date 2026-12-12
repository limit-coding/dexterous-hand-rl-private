#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=6
export PYTHONPATH="$PWD/masshandoff36_src:$PWD/handoff34_src:$PWD/fricppo31_src:$PWD/friction31_src:$PWD/guardwidth28_src:$PWD/uneven27_src:$PWD/fingermat20_src:$PWD/clearppo15_src:$PYTHONPATH"
while pgrep -f '^python touchhandoff35_src/feedback.py .*fusion_touchhandoff35_B$' > /dev/null; do sleep 15; done
for s in 0.85 1.15; do
    out=fusion_masshandoff36_smoke_${s/./p}
    if [[ ! -s run/$out.json ]]; then python masshandoff36_src/mass_trial.py --n 12 --steps 650 --seed 283964 --scale "$s" --out "$out"; fi
done
for spec in '573294 A' '824175 B'; do
    read -r seed lab <<< "$spec"
    for s in 1.15 1.0 0.85; do
        out=fusion_masshandoff36_${lab}_${s/./p}
        if [[ ! -s run/$out.json ]]; then
            python masshandoff36_src/mass_trial.py --n 64 --steps 3000 --seed "$seed" --scale "$s" --out "$out"
        fi
        python fixturelong20_src/gates.py "run/$out.json"
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions reference ordinary recovery
        python friction31_src/ground_check.py "run/$out.json"
    done
done
