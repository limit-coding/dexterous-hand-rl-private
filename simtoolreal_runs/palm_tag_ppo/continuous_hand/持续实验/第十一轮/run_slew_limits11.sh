#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=5 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
for ((i=0;i<160;i++)); do
    if [[ -s run/fusion_fixture10_427519.json ]]; then break; fi
    sleep 10
done
[[ -s run/fusion_fixture10_427519.json ]]
exec python slew11_src/slew_stroke_trial.py --mode limits --seed 583426 --n 180 --steps 3000 --out fusion_slew11_limits
