#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=3
export PYTHONPATH="$PWD/handoff34_src:$PWD/fricppo31_src:$PWD/friction31_src:$PWD/guardwidth28_src:$PWD/uneven27_src:$PWD/fingermat20_src:$PWD/clearppo15_src:$PYTHONPATH"
fit(){
    local family=$1 branch=$2 it=$3 seed=$4 n=$5
    local base=${family}_$branch
    local out=${base}_train_$it
    if [[ ! -s run/$out.json ]]; then
        python handoff34_src/handoff.py --mode fit --domain normal --branch "$branch" --prefix "$base" --iteration "$it" --seed "$seed" --steps 500 --n "$n" --out "$out"
    fi
}
for b in ordinary recovery; do fit fusion_handoff34_smoke "$b" 1 591372 32; done
if [[ ! -s run/fusion_handoff34_smoke_check.json ]]; then
    python handoff34_src/handoff.py --mode validate --domain normal --branch compare --prefix fusion_handoff34_smoke --final-iteration 1 --seed 914765 --n 12 --steps 650 --out fusion_handoff34_smoke_check
fi
for it in 1 2 3 4 5 6; do
    for b in ordinary recovery; do fit fusion_handoff34 "$b" "$it" "$((312974+127*it))" 128; done
done
for spec in '971635 A' '385274 B'; do
    read -r seed lab <<< "$spec"
    for domain in normal zero; do
        out=fusion_handoff34_${lab}_$domain
        if [[ ! -s run/$out.json ]]; then
            python handoff34_src/handoff.py --mode validate --domain "$domain" --branch compare --prefix fusion_handoff34 --final-iteration 6 --seed "$seed" --n 128 --steps 3000 --out "$out"
        fi
        python fixturelong20_src/gates.py "run/$out.json"
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions reference ordinary recovery
        python friction31_src/ground_check.py "run/$out.json"
        python highmu32_src/still.py "run/$out"
    done
done
