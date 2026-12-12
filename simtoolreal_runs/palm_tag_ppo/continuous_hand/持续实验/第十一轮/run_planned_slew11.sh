#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=5 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
for ((i=0;i<240;i++)); do
    if [[ -s run/fusion_slew11_limits.json ]]; then break; fi
    sleep 10
done
[[ -s run/fusion_slew11_limits.json ]]
script=planned_slew11_src/slew_stroke_trial.py
python "$script" --mode curve_screen --seed 814625 --n 180 --steps 1000 --out fusion_curve11_screen
python "$script" --mode curve_validate --seed 467821 --n 200 --steps 3000 --previous fusion_curve11_screen.json --out fusion_curve11_tight
python "$script" --mode curve_validate --seed 205793 --radius-mm 3 --n 200 --steps 3000 --previous fusion_curve11_screen.json --out fusion_curve11_wide
