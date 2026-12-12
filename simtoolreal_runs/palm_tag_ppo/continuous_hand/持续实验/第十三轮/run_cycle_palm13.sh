#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=5 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_palmgap12_285731.json ]]; do sleep 20; done
for item in '613475 4 300' '582463 144 3000' '947152 144 3000'; do
    read -r seed n steps <<< "$item"
    out="fusion_cyclepalm13_$seed"
    if [[ ! -s "run/$out.json" ]]; then
        python cyclepalm13_src/cycle_palm_transfer.py --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
done
