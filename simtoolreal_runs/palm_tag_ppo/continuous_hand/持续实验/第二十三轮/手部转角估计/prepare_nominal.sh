#!/usr/bin/env bash
set -e
source a800_env.sh
export OPENBLAS_NUM_THREADS=1
for label in fit A B; do
    stem="run/fusion_slow21_$label"
    while [[ ! -s "${stem}_examples.npz" ]]; do sleep 20; done
    if [[ ! -s "${stem}_past2.npz" ]]; then python observer23_src/prepare.py "$stem"; fi
done
