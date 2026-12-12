#!/usr/bin/env bash
set -eu
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_cycleend13_wide.json ]]; do sleep 30; done
for spec in '871524 0.5 tight' '658291 3 wide'; do
    read -r seed radius label <<< "$spec"
    out="fusion_cycleend14_$label"
    if [[ ! -s "run/$out.json" ]]; then
        python cycletransfer13_src/cycle_transfer.py --seed "$seed" --n 112 --radius-mm "$radius" --steps 9000 --out "$out"
    fi
done
