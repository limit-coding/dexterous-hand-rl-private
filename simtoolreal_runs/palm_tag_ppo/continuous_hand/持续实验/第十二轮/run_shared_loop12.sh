#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=3 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
entry=sharedloop12_src/shared_sensor_loop.py
for item in 'fit 176482 3 120 smoke' 'fit 847326 32 500 fit' 'select 526397 96 1000 select' 'validate 619842 144 3000 619842' 'validate 295314 144 3000 295314'; do
    read -r mode seed n steps label <<< "$item"
    previous=()
    case "$mode" in
        select) previous=(--previous fusion_sharedloop12_fit);;
        validate) previous=(--previous fusion_sharedloop12_select);;
    esac
    out="fusion_sharedloop12_$label"
    if [[ ! -s "run/$out.json" ]]; then
        python "$entry" --mode "$mode" --seed "$seed" --n "$n" --steps "$steps" "${previous[@]}" --out "$out"
    fi
done
