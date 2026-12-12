#!/usr/bin/env bash
set -e
source surface19_src/env.sh
while [[ ! -s run/fusion_friction31_B_ground.json ]]; do sleep 15; done
python friction31_src/window_motion.py run/fusion_friction31 run/fusion_friction31_shortmotion.json
