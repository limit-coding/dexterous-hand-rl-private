#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_cyclespeed12_814732.json ]]; do sleep 20; done
for spec in '685341 0.5 tight' '427985 3 wide'; do
    read -r seed radius label <<< "$spec"
    out="fusion_cycleend13_$label"
    if [[ ! -s "run/$out.json" ]]; then
        python cycletransfer13_src/cycle_transfer.py --seed "$seed" --n 112 --radius-mm "$radius" --steps 9000 --out "$out"
    fi
done
