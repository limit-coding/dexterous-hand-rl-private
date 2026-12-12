#!/usr/bin/env bash
set -e
source surface19_src/env.sh
for family in friction31 highmu32; do
    for lab in A B; do
        stem=run/fusion_${family}_${lab}
        while [[ ! -s ${stem}_ground.json ]]; do sleep 20; done
        python highmu32_src/still.py "$stem"
    done
done
