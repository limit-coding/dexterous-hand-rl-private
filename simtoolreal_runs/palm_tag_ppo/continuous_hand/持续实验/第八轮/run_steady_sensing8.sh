#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=0
while ps -p 962130 -o args= | grep -q 'print_dynamics_trial.py'; do sleep 15; done
python steady_sensing.py --seed 531874 --n 512 --out fusion_steady_sensing_fit8
python steady_sensing.py --seed 531972 --n 512 --out fusion_steady_sensing_test8
