#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/fricppo31_src:$PWD/friction31_src:$PWD/guardwidth28_src:$PWD/uneven27_src:$PWD/fingermat20_src:$PWD/clearppo15_src:$PYTHONPATH"
python fricppo31_src/build.py
fit(){
    local it=$1 d=$2 n=$3 seed=$4 family=$5
    local base=${family}_$d
    local out=${base}_train_$it
    if [[ ! -s run/$out.json ]]; then
        python fricppo31_src/train.py --mode fit --domain "$d" --prefix "$base" --iteration "$it" --steps 600 --n "$n" --seed "$seed" --out "$out"
    fi
}
for d in normal mixed; do fit 1 "$d" 24 193726 fusion_fricppo31_smoke; done
for d in normal zero; do
    out=fusion_fricppo31_smoke_check_$d
    if [[ ! -s run/$out.json ]]; then
        python fricppo31_src/train.py --mode validate --domain "$d" --prefix fusion_fricppo31_smoke --final-iteration 1 --n 12 --steps 650 --seed 786235 --out "$out"
    fi
done
for it in 1 2 3 4 5 6; do
    for d in normal mixed; do fit "$it" "$d" 128 "$((497135+157*it))" fusion_fricppo31; done
done
for spec in '623541 A' '954672 B'; do
    read -r seed lab <<< "$spec"
    for d in normal zero; do
        out=fusion_fricppo31_${lab}_$d
        if [[ ! -s run/$out.json ]]; then
            python fricppo31_src/train.py --mode validate --domain "$d" --prefix fusion_fricppo31 --final-iteration 6 --steps 3000 --n 128 --seed "$seed" --out "$out"
        fi
        python fixturelong20_src/gates.py "run/$out.json"
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions reference normal mixed
    done
done
