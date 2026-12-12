#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=5
export PYTHONPATH="$PWD/supportmix30_src:$PWD/guardwidth28_src:$PWD/palmoff29_src:$PWD/uneven27_src:$PWD/fingermat20_src:$PWD/clearppo15_src:$PYTHONPATH"
python supportmix30_src/build.py
fit(){
    local it=$1 d=$2 n=$3 seed=$4 family=$5
    local base=${family}_${d}
    local out=${base}_train_${it}
    if [[ ! -s run/$out.json ]]; then
        python supportmix30_src/train.py --mode fit --domain "$d" --prefix "$base" --iteration "$it" --n "$n" --steps 600 --seed "$seed" --out "$out"
    fi
}
for d in normal mixed; do fit 1 "$d" 24 512784 fusion_supportmix30_smoke; done
for d in normal off; do
    out=fusion_supportmix30_smoke_check_$d
    if [[ ! -s run/$out.json ]]; then
        python supportmix30_src/train.py --mode validate --domain "$d" --prefix fusion_supportmix30_smoke --final-iteration 1 --n 12 --steps 650 --seed 926731 --out "$out"
    fi
done
for it in 1 2 3 4 5 6; do
    for d in normal mixed; do fit "$it" "$d" 128 "$((397248+137*it))" fusion_supportmix30; done
done
for spec in '631572 A' '857264 B'; do
    read -r seed lab <<< "$spec"
    for d in normal off; do
        out=fusion_supportmix30_${lab}_${d}
        if [[ ! -s run/$out.json ]]; then
            python supportmix30_src/train.py --mode validate --domain "$d" --prefix fusion_supportmix30 --final-iteration 6 --n 128 --steps 3000 --seed "$seed" --out "$out"
        fi
        python fixturelong20_src/gates.py "run/$out.json"
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions reference normal mixed
    done
done
