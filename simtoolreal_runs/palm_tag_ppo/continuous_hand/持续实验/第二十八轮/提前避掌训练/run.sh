#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=2
export PYTHONPATH="$PWD/guardwidth28_src:$PWD/uneven27_src:$PWD/fingermat20_src:$PWD/clearppo15_src:$PYTHONPATH"
python guardwidth28_src/build.py
fit(){
    local mm=$1 it=$2 seed=$3 n=$4 ticks=$5 prefix=$6
    local out="${prefix}_train_$it"
    if [[ ! -s run/$out.json ]]; then
        python guardwidth28_src/width.py --mode fit --mm "$mm" --prefix "$prefix" --iteration "$it" --seed "$seed" --n "$n" --steps "$ticks" --out "$out"
    fi
}
for mm in 4 10; do fit "$mm" 1 735416 24 550 fusion_guardwidth28_smoke_w$mm; done
if [[ ! -s run/fusion_guardwidth28_smoke_check.json ]]; then
    python guardwidth28_src/width.py --mode validate --prefix fusion_guardwidth28_smoke --final-iteration 1 --seed 246715 --n 8 --steps 550 --out fusion_guardwidth28_smoke_check
fi
for it in 1 2 3 4; do
    for mm in 4 10; do fit "$mm" "$it" "$((843951+197*it))" 96 600 fusion_guardwidth28_w$mm; done
done
for spec in '267148 A' '729841 B'; do
    read -r seed label <<< "$spec"
    out=fusion_guardwidth28_$label
    if [[ ! -s run/$out.json ]]; then
        python guardwidth28_src/width.py --mode validate --prefix fusion_guardwidth28 --final-iteration 4 --seed "$seed" --n 128 --steps 3000 --out "$out"
    fi
    python fixturelong20_src/gates.py "run/$out.json"
    python scanend16_src/palm_success_poses.py "run/$out.json" --conditions reference width4 width10
done
