#!/usr/bin/env bash
set -e
source surface19_src/env.sh
for lab in A B; do
    stem=run/fusion_longfric32_$lab
    while [[ ! -s $stem.json ]]; do sleep 25; done
    python longfric32_src/ground.py "$stem"
done
