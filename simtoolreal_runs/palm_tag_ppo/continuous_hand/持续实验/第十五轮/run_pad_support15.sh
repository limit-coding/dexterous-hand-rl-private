#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=6 OPENBLAS_NUM_THREADS=1 GMH15_PAD_SEPARATE=1
export SPIN_CONFIG=~/simtoolreal-gmh15-3090/stable60_v2/run/runs/00_GMH15CubeV2_measured7_s0/config.yaml
export GMH15_PAD_ASSETS=/tmp/lc_gmh15/code/assets/gmh15
export PYTHONPATH="$PWD/scanpad15_src:$PWD/padmodel14_src:$PWD/slowcycle13_src:$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_scanpad15_927465.json ]]; do sleep 20; done
for spec in 'fit 819362 6 210 smoke' 'fit 852147 64 350 fit' 'select 394127 112 1000 select' 'validate 926381 160 3000 926381' 'validate 481376 160 3000 481376'; do
    read -r mode seed n steps label <<< "$spec"
    out="fusion_padsupport15_$label"
    previous=()
    if [[ "$mode" = select ]]; then previous=(--previous fusion_padsupport15_fit); fi
    if [[ "$mode" = validate ]]; then previous=(--previous fusion_padsupport15_select); fi
    if [[ ! -s "run/$out.json" ]]; then
        python scanpad15_src/pad_support_training.py --mode "$mode" "${previous[@]}" --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
done
