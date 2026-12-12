#!/usr/bin/env bash
set -e
source a800_env.sh
export CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/cycletransfer13_src:$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_cyclefriction13_519284.json ]]; do sleep 30; done
for seed in 571426 983257; do
    for label in original repeat warped; do
        cycle=0
        if [[ "$label" = warped ]]; then cycle=1; fi
        out="fusion_matchedcycle14_${seed}_$label"
        if [[ ! -s "run/$out.json" ]]; then
            python cycletransfer13_src/matched_cycle_replay.py --seed "$seed" --cycle "$cycle" --out "$out"
        fi
    done
    base="run/fusion_matchedcycle14_$seed"
    python cycletransfer13_src/matched_cycle_audit.py "${base}_audit.json" "${base}_original.json" "${base}_repeat.json" "${base}_warped.json"
done
