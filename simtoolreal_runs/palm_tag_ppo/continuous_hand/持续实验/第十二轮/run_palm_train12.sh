#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=6 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
entry=palm12_src/palm_free_training.py
python "$entry" --mode fit --steps 500 --seed 914267 --n 32 --out fusion_palmtrain12_fit
python "$entry" --mode select --steps 1000 --seed 658312 --n 96 --previous fusion_palmtrain12_fit --out fusion_palmtrain12_select
for seed in 731854 489651; do
    python "$entry" --mode validate --steps 3000 --seed "$seed" --n 144 --previous fusion_palmtrain12_select --out "fusion_palmtrain12_${seed}"
done
