#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=6
export PYTHONPATH="$PWD/support29_src:$PWD/guardwidth28_src:$PWD/uneven27_src:$PWD/fingermat20_src:$PWD/clearppo15_src:$PYTHONPATH"
fit(){
    local branch=$1 it=$2 n=$3 seed=$4 prefix=$5
    local out=${prefix}_train_$it
    if [[ ! -s run/$out.json ]]; then
        python support29_src/support.py --mode fit --branch "$branch" --prefix "$prefix" --iteration "$it" --seed "$seed" --steps 520 --n "$n" --out "$out"
    fi
}
for b in stroke support; do fit "$b" 1 24 482137 "fusion_support29_smoke_$b"; done
if [[ ! -s run/fusion_support29_smoke_check.json ]]; then
    python support29_src/support.py --mode validate --branch compare --prefix fusion_support29_smoke --final-iteration 1 --steps 650 --n 8 --seed 341695 --out fusion_support29_smoke_check
fi
for it in 1 2 3 4 5 6; do
    for b in stroke support; do fit "$b" "$it" 128 "$((614285+173*it))" "fusion_support29_$b"; done
done
for spec in '247618 A' '975231 B'; do
    read -r seed label <<< "$spec"
    out=fusion_support29_$label
    if [[ ! -s run/$out.json ]]; then
        python support29_src/support.py --mode validate --branch compare --prefix fusion_support29 --final-iteration 6 --steps 3000 --n 128 --seed "$seed" --out "$out"
    fi
    python fixturelong20_src/gates.py "run/$out.json"
    python scanend16_src/palm_success_poses.py "run/$out.json" --conditions reference stroke support
done
