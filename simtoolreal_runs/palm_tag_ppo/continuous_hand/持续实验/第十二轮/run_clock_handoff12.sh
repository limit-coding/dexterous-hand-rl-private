#!/usr/bin/env bash
set -eu
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=5 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
for spec in '607983 24 200' '624751 160 3000' '958162 160 3000'; do
    read -r seed n steps <<< "$spec"
    stem="fusion_clockhandoff12_${seed}"
    if [[ ! -s "run/$stem.json" ]]; then
        python clockhandoff12_src/clock_handoff.py --steps "$steps" --seed "$seed" --n "$n" --out "$stem"
    fi
done
