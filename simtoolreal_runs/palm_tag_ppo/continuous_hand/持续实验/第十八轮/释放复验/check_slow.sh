#!/usr/bin/env bash
set -e
case "$1" in
    a800) source a800_env.sh; rows=(A B longA);;
    3090)
        source /tmp/lc_gmh15/environment.sh
        cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
        rows=(longB);;
esac
export OPENBLAS_NUM_THREADS=1
for label in "${rows[@]}"; do
    stem=run/fusion_spawnfixture18_$label
    while [[ ! -s "$stem.json" ]]; do sleep 20; done
    python spawn18_src/slow_windows.py "$stem.json"
done
