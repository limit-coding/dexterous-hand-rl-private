#!/usr/bin/env bash
set -e
source /fs/fast/u2024000985/Tao/dextrous/gmh15_cube/spin_hand_60/palm_tag_ppo/continuous_hand/a800_env.sh
export CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
for ((i=0;i<720;i++)); do
    if [[ -s run/fusion_slew11_select.json && -s run/fusion_print_train10_wide.json ]]; then break; fi
    sleep 15
done
[[ -s run/fusion_slew11_select.json && -s run/fusion_print_train10_wide.json ]]
python combined11_src/combined_feedback_trial.py --seed 385629 --n 180 --radius-mm .5 --out fusion_combined11_tight
python combined11_src/combined_feedback_trial.py --seed 864235 --n 180 --radius-mm 3 --out fusion_combined11_wide
