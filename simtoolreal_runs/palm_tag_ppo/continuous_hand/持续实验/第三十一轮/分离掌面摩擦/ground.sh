#!/usr/bin/env bash
set -e
source surface19_src/env.sh
for lab in A B; do
    stem=run/fusion_friction31_$lab
    while [[ ! -s ${stem}_gates.json ]]; do sleep 25; done
    python friction31_src/ground_check.py "$stem.json"
done
