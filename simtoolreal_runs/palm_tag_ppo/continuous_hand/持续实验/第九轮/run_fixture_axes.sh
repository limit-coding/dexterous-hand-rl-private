#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=5
python fixture_axes_trial.py --seed 715683 --n 180 --out fusion_fixture_axes9_screen
python fixture_axes_trial.py --seed 359208 --n 180 --out fusion_fixture_axes9_repeat
