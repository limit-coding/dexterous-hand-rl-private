#!/usr/bin/env bash
set -e
source /fs/fast/u2024000985/Tao/dextrous/gmh15_cube/spin_hand_60/palm_tag_ppo/continuous_hand/a800_env.sh
export CUDA_VISIBLE_DEVICES=4 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_slew11_wide.json ]]; do sleep 15; done
entry=incoming11_src/incoming_stroke.py
python "$entry" --mode fit --seed 659278 --n 48 --steps 500 --out fusion_incoming11_fit
python "$entry" --mode select --seed 192857 --n 128 --steps 1000 --previous fusion_incoming11_fit --out fusion_incoming11_select
for seed in 832569 357194; do
    python "$entry" --mode validate --seed "$seed" --n 160 --steps 3000 --previous fusion_incoming11_select --out "fusion_incoming11_${seed}"
done
