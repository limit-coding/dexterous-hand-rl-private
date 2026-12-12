#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export PYTHONPATH="$PWD/padtrain22_src:$PWD/fingermat20_src:$PWD/clearppo15_src:$PYTHONPATH"
entry=padtrain22_src/train.py
for branch in constant varied; do
    prefix="fusion_padtrain22_smoke_$branch"
    for i in 1 2; do
        out="${prefix}_$i"
        if [[ ! -s "run/$out.json" ]]; then
            python "$entry" --mode fit --branch "$branch" --prefix "$prefix" --iteration "$i" --seed "$((745182+i))" --n 8 --steps 210 --out "$out"
        fi
    done
done
while [[ ! -s run/fusion_slip21_B.json ]]; do sleep 20; done
for i in $(seq 1 8); do
    for branch in constant varied; do
        prefix="fusion_padtrain22_$branch"
        out="${prefix}_train_$i"
        if [[ ! -s "run/$out.json" ]]; then
            python "$entry" --mode fit --branch "$branch" --prefix "$prefix" --iteration "$i" --seed "$((647512+173*i))" --n 64 --steps 1000 --out "$out"
        fi
    done
done
for branch in constant varied; do
    prefix="fusion_padtrain22_$branch"
    if [[ ! -s "run/${prefix}_select.json" ]]; then
        python "$entry" --mode select --branch "$branch" --prefix "$prefix" --seed 587362 --n 80 --steps 1000 --out "${prefix}_select"
    fi
done
for seed in 862714 354981; do
    out="fusion_padtrain22_$seed"
    if [[ ! -s "run/$out.json" ]]; then
        python "$entry" --mode validate --branch compare --prefix fusion_padtrain22 --seed "$seed" --n 96 --steps 3000 --out "$out"
    fi
    python scanend16_src/palm_success_poses.py "run/$out.json" --conditions pad80_warm pad80_constant pad80_varied pad50_warm pad50_constant pad50_varied pad30_warm pad30_constant pad30_varied
done
