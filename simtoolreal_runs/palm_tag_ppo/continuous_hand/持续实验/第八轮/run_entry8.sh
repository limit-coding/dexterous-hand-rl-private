#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=5
python entry_choice_rollout.py --seed 168429 --n 512 --out fusion_entry_fit8
python entry_choice.py run/fusion_entry_fit8.json run/fusion_entry_selector8.json
python entry_choice_rollout.py --seed 834216 --n 240 --selector fusion_entry_selector8.json --out fusion_entry_validate8
