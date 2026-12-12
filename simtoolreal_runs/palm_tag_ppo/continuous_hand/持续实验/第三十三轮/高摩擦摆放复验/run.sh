#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$PWD/fixturemu33_src:$PWD/highmu32_src:$PWD/friction31_src:$PWD/guardmaterial28_src:$PWD/uneven27_src:$PWD/guardlong24_src:$PWD/clearppo15_src:$PWD/rate23_src:$PWD/fingermat20_src:$PYTHONPATH"
for spec in '836194 A' '275963 B'; do
    read -r seed lab <<< "$spec"
    for pair in '0.5 tight' '1.0 wide'; do
        read -r radius setting <<< "$pair"
        out=fusion_fixturemu33_${lab}_$setting
        if [[ ! -s run/$out.json ]]; then python fixturemu33_src/fixture.py --seed "$seed" --radius-mm "$radius" --out "$out"; fi
        python fixturelong20_src/gates.py "run/$out.json"
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions nominal zero both080 both120
        python friction31_src/ground_check.py "run/$out.json"
        python highmu32_src/still.py "run/$out"
    done
done
