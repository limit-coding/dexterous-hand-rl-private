#!/usr/bin/env bash
set -e
source /fs/fast/u2024000985/Tao/dextrous/gmh15_cube/spin_hand_60/palm_tag_ppo/continuous_hand/a800_env.sh
export CUDA_VISIBLE_DEVICES=4 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
script=slew11_src/slew_stroke_trial.py
python "$script" --mode train --seed 657249 --n 64 --steps 300 --out fusion_slew11_g1
python "$script" --mode train --seed 367294 --n 64 --steps 300 --previous fusion_slew11_g1.json --out fusion_slew11_g2
python "$script" --mode train --seed 149632 --n 80 --steps 600 --previous fusion_slew11_g2.json --out fusion_slew11_g3
python "$script" --mode select --seed 627394 --n 240 --steps 600 --previous fusion_slew11_g3.json --out fusion_slew11_select
python "$script" --mode validate --seed 732654 --n 180 --steps 3000 --previous fusion_slew11_select.json --out fusion_slew11_tight
python "$script" --mode validate --seed 592364 --n 180 --steps 3000 --radius-mm 3 --previous fusion_slew11_select.json --out fusion_slew11_wide
