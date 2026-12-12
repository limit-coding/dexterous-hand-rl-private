#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 GMH15_PAD_SEPARATE=1
export SPIN_CONFIG=~/simtoolreal-gmh15-3090/stable60_v2/run/runs/00_GMH15CubeV2_measured7_s0/config.yaml
export GMH15_PAD_ASSETS=/tmp/lc_gmh15/code/assets/gmh15
export PYTHONPATH="$PWD/padrisk16_src:$PWD/padmodel14_src:$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_cycleend14_wide.json ]]; do sleep 20; done
for spec in 'fit 294758 384 210 smoke' 'fit 529481 1152 350 fit' 'select 672183 1152 1000 select' 'validate 973526 1024 3000 973526' 'validate 416732 1024 3000 416732'; do
    read -r mode seed n steps label <<< "$spec"
    out="fusion_padrisk16_$label"
    previous=()
    if [[ "$mode" = select ]]; then previous=(--previous fusion_padrisk16_fit); fi
    if [[ "$mode" = validate ]]; then previous=(--previous fusion_padrisk16_select); fi
    if [[ ! -s "run/$out.json" ]]; then
        python padrisk16_src/pad_risk_recovery.py --mode "$mode" "${previous[@]}" --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
done
