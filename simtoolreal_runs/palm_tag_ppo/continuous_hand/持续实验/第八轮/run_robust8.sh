#!/usr/bin/env bash
set -e
source a800_env.sh
export CUDA_VISIBLE_DEVICES=1
common=(--anchor entry_anchor_mixed7.json --prioritize-hold)
mix=(--mixed-starts --orientation-deg 5)
train=(--difficult-starts fusion_entry_hard8.npz --n 64 --population 20)
python robust_entry8.py "${common[@]}" "${mix[@]}" "${train[@]}" --steps 300 --seed 672035 --out fusion_robust8_g1
python robust_entry8.py "${common[@]}" "${mix[@]}" "${train[@]}" --steps 300 --seed 681947 --previous fusion_robust8_g1.json --out fusion_robust8_g2
python robust_entry8.py "${common[@]}" "${mix[@]}" "${train[@]}" --steps 600 --seed 692384 --previous fusion_robust8_g2.json --out fusion_robust8_g3
python robust_entry8.py "${common[@]}" "${mix[@]}" --n 240 --steps 600 --seed 713258 --previous fusion_robust8_g3.json --finalists 4 --out fusion_robust8_select
python robust_entry8.py "${common[@]}" --orientation-deg 5 --n 150 --steps 3000 --seed 729154 --previous fusion_robust8_select.json --finalists 1 --out fusion_robust8_wide_tilt
python robust_entry8.py "${common[@]}" --n 150 --steps 3000 --seed 743920 --previous fusion_robust8_select.json --finalists 1 --out fusion_robust8_wide
