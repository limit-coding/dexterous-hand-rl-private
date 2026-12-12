#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
for item in 'fit 583261 4 300 smoke' 'fit 458691 48 750 fit' 'select 297568 96 1000 select' 'validate 375842 192 3000 375842' 'validate 814732 192 3000 814732'; do
    read -r mode seed n steps label <<< "$item"
    previous=()
    case "$mode" in
        select) previous=(--previous fusion_cyclespeed12_fit);;
        validate) previous=(--previous fusion_cyclespeed12_select);;
    esac
    out="fusion_cyclespeed12_$label"
    if [[ ! -s "run/$out.json" ]]; then
        python cyclespeed12b_src/cycle_speed_training.py --mode "$mode" --seed "$seed" --n "$n" --steps "$steps" "${previous[@]}" --out "$out"
    fi
done
