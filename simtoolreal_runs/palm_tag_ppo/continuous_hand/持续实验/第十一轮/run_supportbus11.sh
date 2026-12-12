#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=5 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_curve11_wide.json ]]; do sleep 15; done
entry=supportbus11_src/five_finger_support.py
python "$entry" --mode fit --n 64 --steps 300 --seed 638271 --out fusion_supportbus11_fit
python "$entry" --mode select --n 144 --steps 1000 --seed 497283 --previous fusion_supportbus11_fit --out fusion_supportbus11_select
for seed in 721463 153648; do
    python "$entry" --mode validate --n 160 --steps 3000 --seed "$seed" --previous fusion_supportbus11_select --out "fusion_supportbus11_${seed}"
done
