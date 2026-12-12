#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/endurance27_src:$PWD/padtrain22_src:$PWD/fingermat20_src:$PWD/clearppo15_src:$PYTHONPATH"
entry=endurance27_src/endurance.py
run_one(){
    branch=$1 prefix=$2 it=$3 seed=$4 n=$5 steps=$6
    out="${prefix}_train_$it"
    if [[ ! -s "run/$out.json" ]]; then
        python "$entry" --mode fit --branch "$branch" --prefix "$prefix" --iteration "$it" --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
}
make_room(){
    if [[ -s guardlong24_src/frozen.json ]]; then
        while [[ ! -s run/fusion_guardlong24_473512_successful_poses.npz ]]; do sleep 25; done
    fi
}
for b in ordinary pace; do
    run_one "$b" "fusion_pace27_smoke_$b" 1 539761 24 750
done
if [[ ! -s run/fusion_pace27_smoke_check.json ]]; then
    python "$entry" --mode validate --branch compare --prefix fusion_pace27_smoke --final-iteration 1 --seed 748295 --n 6 --steps 750 --out fusion_pace27_smoke_check
fi
for it in 1 2 3; do
    for b in ordinary pace; do
        make_room
        run_one "$b" "fusion_pace27_$b" "$it" "$((563912+it*173))" 96 3000
    done
done
for spec in '293851 A' '674192 B'; do
    read -r seed label <<< "$spec"
    make_room
    out="fusion_pace27_$label"
    if [[ ! -s "run/$out.json" ]]; then
        python "$entry" --mode validate --branch compare --prefix fusion_pace27 --final-iteration 3 --seed "$seed" --n 96 --steps 3000 --out "$out"
    fi
    python scanend16_src/palm_success_poses.py "run/$out.json" --conditions pad80_warm pad80_ordinary pad80_pace pad50_warm pad50_ordinary pad50_pace pad30_warm pad30_ordinary pad30_pace
done
