#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_recovery10_265093_effects.json ]]; do sleep 15; done
entry=contact11_src/slew_entry_trial.py
python "$entry" --mode fit --seed 185426 --steps 300 --n 48 --out fusion_slewentry11_fit
python "$entry" --mode select --seed 724836 --steps 1000 --n 144 --previous fusion_slewentry11_fit --out fusion_slewentry11_select
for seed in 548739 359271; do
    python "$entry" --mode validate --seed "$seed" --steps 3000 --n 180 --previous fusion_slewentry11_select --out "fusion_slewentry11_${seed}"
done
