#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=5
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
exec python fixture_print9_src/print_fixture_trial.py --seed 345781 --n 180 --out fusion_print_multiaxis9
