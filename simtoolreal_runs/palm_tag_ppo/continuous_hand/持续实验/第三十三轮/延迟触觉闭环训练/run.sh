#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=5
export PYTHONPATH="$PWD/ageppo33_src:$PWD/highmu32_src:$PWD/friction31_src:$PWD/uneven27_src:$PWD/endurance27_src:$PWD/padtrain22_src:$PWD/fingermat20_src:$PWD/clearppo15_src:$PYTHONPATH"
fit(){
    local family=$1 branch=$2 lag=$3 it=$4 seed=$5 n=$6 steps=$7
    local base=${family}_$branch
    local out=${base}_train_$it
    if [[ ! -s run/$out.json ]]; then
        python ageppo33_src/train.py --mode fit --branch "$branch" --lag "$lag" --prefix "$base" --iteration "$it" --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
}
fit fusion_ageppo33_smoke ordinary 0 1 497681 24 750
fit fusion_ageppo33_smoke lagged 10 1 497681 24 750
if [[ ! -s run/fusion_ageppo33_smoke_check.json ]]; then
    python ageppo33_src/train.py --mode validate --branch compare --lag 10 --prefix fusion_ageppo33_smoke --final-iteration 1 --seed 318245 --n 12 --steps 750 --out fusion_ageppo33_smoke_check
fi
for it in 1 2 3 4; do
    for spec in 'ordinary 0' 'lagged 10'; do
        read -r branch lag <<< "$spec"
        fit fusion_ageppo33 "$branch" "$lag" "$it" "$((619482+it*167))" 96 1800
    done
done
for spec in '491328 A' '865712 B'; do
    read -r seed lab <<< "$spec"
    for lag in 10 0; do
        out=fusion_ageppo33_${lab}_${lag}
        if [[ ! -s run/$out.json ]]; then
            python ageppo33_src/train.py --mode validate --branch compare --lag "$lag" --prefix fusion_ageppo33 --final-iteration 4 --seed "$seed" --n 96 --steps 3000 --out "$out"
        fi
        python fixturelong20_src/gates.py "run/$out.json"
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions warm ordinary lagged
        python friction31_src/ground_check.py "run/$out.json"
        python highmu32_src/still.py "run/$out"
    done
done
