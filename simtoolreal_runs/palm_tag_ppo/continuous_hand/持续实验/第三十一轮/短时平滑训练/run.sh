#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=6
export PYTHONPATH="$PWD/smooth31_src:$PWD/endurance27_src:$PWD/padtrain22_src:$PWD/fingermat20_src:$PWD/clearppo15_src:$PYTHONPATH"
fit(){
    local root=$1 branch=$2 it=$3 seed=$4 n=$5 steps=$6
    local head=${root}_${branch}
    local out=${head}_train_${it}
    if [[ ! -s run/$out.json ]]; then
        python smooth31_src/train.py --mode fit --branch "$branch" --prefix "$head" --iteration "$it" --seed "$seed" --steps "$steps" --n "$n" --out "$out"
    fi
}
for branch in ordinary smooth; do fit fusion_smooth31_smoke "$branch" 1 572314 24 750; done
if [[ ! -s run/fusion_smooth31_smoke_check.json ]]; then
    python smooth31_src/train.py --mode validate --branch compare --prefix fusion_smooth31_smoke --final-iteration 1 --seed 192748 --steps 750 --n 8 --out fusion_smooth31_smoke_check
fi
for it in 1 2 3 4; do
    for branch in ordinary smooth; do fit fusion_smooth31 "$branch" "$it" "$((364512+it*157))" 96 1800; done
done
for spec in '618375 A' '924157 B'; do
    read -r seed lab <<< "$spec"
    out=fusion_smooth31_${lab}
    if [[ ! -s run/$out.json ]]; then
        python smooth31_src/train.py --mode validate --branch compare --prefix fusion_smooth31 --final-iteration 4 --seed "$seed" --steps 3000 --n 96 --out "$out"
    fi
    python fixturelong20_src/gates.py "run/$out.json"
    python scanend16_src/palm_success_poses.py "run/$out.json" --conditions pad80_warm pad80_ordinary pad80_smooth pad50_warm pad50_ordinary pad50_smooth
done
python smooth31_src/window_motion.py run/fusion_smooth31 run/fusion_smooth31_shortmotion.json
