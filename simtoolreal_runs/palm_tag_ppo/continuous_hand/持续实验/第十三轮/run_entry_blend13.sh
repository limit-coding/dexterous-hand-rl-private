#!/usr/bin/env bash
set -e
source /fs/fast/u2024000985/Tao/dextrous/gmh15_cube/spin_hand_60/palm_tag_ppo/continuous_hand/a800_env.sh
export CUDA_VISIBLE_DEVICES=4 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_incoming11_357194.json ]]; do sleep 20; done
for item in 'fit 713629 4 200 smoke' 'fit 281694 64 300 fit' 'select 546387 128 800 select' 'validate 195274 160 3000 195274' 'validate 894136 160 3000 894136'; do
    read -r mode seed n steps label <<< "$item"
    out="fusion_entryblend13_$label"
    previous=()
    case "$mode" in
        select) previous=(--previous fusion_entryblend13_fit);;
        validate) previous=(--previous fusion_entryblend13_select);;
    esac
    if [[ ! -s "run/$out.json" ]]; then
        python entryblend13_src/transition_blend_training.py --mode "$mode" --seed "$seed" --n "$n" --steps "$steps" "${previous[@]}" --out "$out"
    fi
done
