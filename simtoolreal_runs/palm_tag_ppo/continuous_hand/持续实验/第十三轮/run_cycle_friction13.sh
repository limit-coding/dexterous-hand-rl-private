#!/usr/bin/env bash
set -e
source /fs/fast/u2024000985/Tao/dextrous/gmh15_cube/spin_hand_60/palm_tag_ppo/continuous_hand/a800_env.sh
export CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
for spec in '961302 4 300' '387416 144 3000' '519284 144 3000'; do
    read -r seed n steps <<< "$spec"
    out="fusion_cyclefriction13_$seed"
    if [[ ! -s "run/$out.json" ]]; then
        python cycletransfer13_src/cycle_transfer.py --test-friction --n "$n" --seed "$seed" --radius-mm .5 --steps "$steps" --out "$out"
    fi
done
