#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=5
while ps -p 945547 -o args= | grep -q 'entry_choice_rollout.py'; do sleep 15; done
exec python endurance_video8.py --n 32 --seed 349716 --out fusion_endurance_video8 --record-video
