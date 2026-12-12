#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=3
python height_conditioned_stroke.py --mode train --seed 246971 --n 80 --steps 300 --out fusion_height9_g1
python height_conditioned_stroke.py --mode train --seed 758162 --n 80 --steps 300 --previous fusion_height9_g1.json --out fusion_height9_g2
python height_conditioned_stroke.py --mode train --seed 629457 --n 96 --steps 600 --previous fusion_height9_g2.json --out fusion_height9_g3
python height_conditioned_stroke.py --mode select --seed 153728 --n 240 --steps 600 --previous fusion_height9_g3.json --out fusion_height9_select
gate=$(cat run/height_gate_mean.txt)
python height_conditioned_stroke.py --mode validate --seed 819427 --n 256 --steps 3000 --mean-gate "$gate" --previous fusion_height9_select.json --out fusion_height9_test1
python height_conditioned_stroke.py --mode validate --seed 367512 --n 256 --steps 3000 --mean-gate "$gate" --previous fusion_height9_select.json --out fusion_height9_test2
