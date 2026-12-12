#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=6 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_sdkholdout12_764285.json ]]; do sleep 20; done
for seed in 739581 624813 456298; do
    n=128
    steps=3000
    if ((seed==739581)); then n=4; steps=300; fi
    for clock in regular sdk; do
        out="fusion_slowcycle13_${clock}_$seed"
        if [[ ! -s "run/$out.json" ]]; then
            python slowcycle13_src/slow_cycle_transfer.py --clock "$clock" --seed "$seed" --n "$n" --steps "$steps" --out "$out"
        fi
    done
done
