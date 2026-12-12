#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=6
export PYTHONPATH="$PWD/preshape31_src:$PWD/guardmaterial28_src:$PWD/uneven27_src:$PWD/guardlong24_src:$PWD/clearppo15_src:$PWD/rate23_src:$PWD/fingermat20_src:$PYTHONPATH"
python preshape31_src/build.py
for spec in '765492 12 650 smoke' '824173 128 3000 A' '397561 128 3000 B'; do
    read -r seed n steps lab <<< "$spec"
    out=fusion_preshape31_$lab
    if [[ ! -s run/$out.json ]]; then
        python preshape31_src/trial.py --n "$n" --steps "$steps" --seed "$seed" --out "$out"
    fi
    if [[ $steps == 3000 ]]; then
        python fixturelong20_src/gates.py "run/$out.json"
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions original closer wider
    fi
done
