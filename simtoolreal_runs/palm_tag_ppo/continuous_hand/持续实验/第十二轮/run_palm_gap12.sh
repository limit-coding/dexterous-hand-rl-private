#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=5 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
for item in 'fit 862514 4 160 smoke' 'fit 632894 40 500 fit' 'select 391762 96 1000 select' 'validate 573492 144 3000 573492' 'validate 285731 144 3000 285731'; do
    read -r mode seed n steps label <<< "$item"
    previous=()
    case "$mode" in
        select) previous=(--previous fusion_palmgap12_fit);;
        validate) previous=(--previous fusion_palmgap12_select);;
    esac
    out="fusion_palmgap12_$label"
    if [[ ! -s "run/$out.json" ]]; then
        python palmgap12_src/palm_gap_training.py --seed "$seed" --n "$n" --steps "$steps" --mode "$mode" "${previous[@]}" --out "$out"
    fi
done
