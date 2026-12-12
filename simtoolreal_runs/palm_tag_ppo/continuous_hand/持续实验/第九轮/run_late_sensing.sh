#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=6
for ((i=0; i<120; i++)); do
    if [[ -s run/fusion_print_repeat8.json ]]; then break; fi
    sleep 10
done
[[ -s run/fusion_print_repeat8.json ]]
exec python steady_sensing_long9.py --seconds 180 --n 400 --seed 948613 --out fusion_late_sensing9
