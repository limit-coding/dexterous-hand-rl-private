#!/usr/bin/env bash
set -e
source surface19_src/env.sh
for seed in 618734 285641; do
    out="run/fusion_spawnppo18_$seed"
    while [[ ! -s "$out.json" ]]; do sleep 25; done
    python fixturelong20_src/early_drops.py "$out.json"
    python spawn18_src/slow_windows.py "$out.json"
done
