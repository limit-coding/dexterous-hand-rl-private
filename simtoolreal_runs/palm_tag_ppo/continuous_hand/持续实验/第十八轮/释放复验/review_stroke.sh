#!/usr/bin/env bash
set -e
source a800_env.sh
export OPENBLAS_NUM_THREADS=1
for label in A B longA; do
    stem="run/fusion_spawnfixture18_$label"
    while [[ ! -s "$stem.json" ]]; do sleep 30; done
    python spawn18_src/first_stroke.py "$stem.json"
done
