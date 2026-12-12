#!/usr/bin/env bash
set -e
source /fs/fast/u2024000985/Tao/dextrous/gmh15_cube/spin_hand_60/palm_tag_ppo/continuous_hand/a800_env.sh
export CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
entry=print_training10_src/train_grasp_transition.py
common=(--anchor sixth_anchor10.json --orientation-deg 5)
python "$entry" "${common[@]}" --print-fixture mixed --seed 684927 --n 48 --steps 300 --population 14 --out fusion_print_train10_g1
python "$entry" "${common[@]}" --print-fixture mixed --seed 317659 --n 48 --steps 300 --population 14 --previous fusion_print_train10_g1.json --out fusion_print_train10_g2
python "$entry" "${common[@]}" --print-fixture mixed --seed 946352 --n 64 --steps 600 --population 14 --previous fusion_print_train10_g2.json --out fusion_print_train10_g3
python "$entry" "${common[@]}" --print-fixture mixed --seed 537291 --n 240 --steps 600 --previous fusion_print_train10_g3.json --finalists 4 --out fusion_print_train10_select
python "$entry" "${common[@]}" --print-fixture tight_tilt --seed 793264 --n 180 --steps 3000 --previous fusion_print_train10_select.json --finalists 1 --out fusion_print_train10_tight
python "$entry" "${common[@]}" --print-fixture wide_tilt --seed 246389 --n 180 --steps 3000 --previous fusion_print_train10_select.json --finalists 1 --out fusion_print_train10_wide
