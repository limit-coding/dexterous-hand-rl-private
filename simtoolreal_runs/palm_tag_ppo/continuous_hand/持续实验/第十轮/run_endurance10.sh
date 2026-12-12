#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=6
exec python endurance_ten10.py --seed 684213 --n 96 --minutes 10 --print-model --out fusion_endurance10
