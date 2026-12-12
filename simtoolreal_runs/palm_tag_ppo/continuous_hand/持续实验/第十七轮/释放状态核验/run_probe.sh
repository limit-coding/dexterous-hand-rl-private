#!/usr/bin/env bash
set -e
source a800_env.sh
export GMH15_PAD_SEPARATE=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=5 GMH15_PAD_ASSETS="$spin_root/physics/assets/gmh15"
export PYTHONPATH="$PWD/releaseprobe17_src:$PWD/fixture17_src:$PWD/padmaterial16_src:$PWD:${PYTHONPATH:-}"
for setter in double single; do
    python releaseprobe17_src/probe_release.py --setter "$setter"
done
