#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=3
export PYTHONPATH="$PWD/pairedfusion36_src:$PWD/fricppo31_src:$PWD/friction31_src:$PWD/guardwidth28_src:$PWD/uneven27_src:$PWD/fingermat20_src:$PWD/clearppo15_src:$PYTHONPATH"
fit(){
    local family=$1 branch=$2 it=$3 seed=$4 n=$5
    local base=${family}_$branch
    local out=${base}_train_$it
    if [[ ! -s run/$out.json ]]; then
        python pairedfusion36_src/fit.py --domain normal --mode fit --branch "$branch" --prefix "$base" --iteration "$it" --seed "$seed" --n "$n" --steps 500 --out "$out"
    fi
}
for b in plain coupled; do fit fusion_paired36_smoke "$b" 1 264971 24; done
if [[ ! -s run/fusion_paired36_smoke_check.json ]]; then
    python pairedfusion36_src/fit.py --domain normal --mode validate --branch compare --prefix fusion_paired36_smoke --final-iteration 1 --seed 648529 --n 12 --steps 650 --out fusion_paired36_smoke_check
fi
for it in 1 2 3 4 5 6; do
    for b in plain coupled; do fit fusion_paired36 "$b" "$it" "$((538216+179*it))" 128; done
done
for spec in '873612 A' '426791 B'; do
    read -r seed lab <<< "$spec"
    for domain in normal zero; do
        out=fusion_paired36_${lab}_$domain
        if [[ ! -s run/$out.json ]]; then
            python pairedfusion36_src/fit.py --domain "$domain" --mode validate --branch compare --prefix fusion_paired36 --final-iteration 6 --seed "$seed" --n 128 --steps 3000 --out "$out"
        fi
        python fixturelong20_src/gates.py "run/$out.json"
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions reference plain coupled
        python friction31_src/ground_check.py "run/$out.json"
    done
done
