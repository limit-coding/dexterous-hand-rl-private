#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=6
export PYTHONPATH="$PWD/vectorppo25_src:$PWD/padtrain22_src:$PWD/fingermat20_src:$PWD/clearppo15_src:$PYTHONPATH"
entry=vectorppo25_src/directional.py
fit() {
    branch=$1 prefix=$2 iteration=$3 seed=$4 n=$5 steps=$6
    stem="${prefix}_train_$iteration"
    if [[ ! -s "run/$stem.json" ]]; then
        python "$entry" --mode fit --branch "$branch" --prefix "$prefix" --iteration "$iteration" --seed "$seed" --n "$n" --steps "$steps" --out "$stem"
    fi
}
compare() {
    prefix=$1 it=$2 seed=$3 n=$4 steps=$5
    out="${prefix}_$seed"
    if [[ ! -s "run/$out.json" ]]; then
        python "$entry" --mode validate --branch compare --prefix "$prefix" --final-iteration "$it" --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
}
for b in magnitude direction; do
    fit "$b" "fusion_vectorppo25_smoke_$b" 1 728165 8 210
done
compare fusion_vectorppo25_smoke 1 451982 6 210
for i in 1 2 3 4; do
    for b in magnitude direction; do
        fit "$b" "fusion_vectorppo25_$b" "$i" "$((615294+i*149))" 64 1000
    done
done
for seed in 912754 387195; do
    compare fusion_vectorppo25 4 "$seed" 96 3000
    python scanend16_src/palm_success_poses.py "run/fusion_vectorppo25_$seed.json" --conditions pad80_warm pad80_magnitude pad80_direction pad50_warm pad50_magnitude pad50_direction pad30_warm pad30_magnitude pad30_direction
done
