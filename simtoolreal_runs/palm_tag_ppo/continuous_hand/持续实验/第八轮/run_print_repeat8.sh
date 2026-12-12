#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=6
while ps -p 964297 -o args= | grep -q 'late_phase_trial.py'; do sleep 15; done
exec python print_dynamics_repeat8.py --seed 613479 --n 240 --radius-mm 3 --sham --out fusion_print_repeat8
