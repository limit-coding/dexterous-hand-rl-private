#!/usr/bin/env bash
set -e
source surface19_src/env.sh
for seed in 815349 432685; do
    if [[ ! -s "run/fusion_warning19_$seed.json" ]]; then
        python surface19_src/warning_check.py --seed "$seed"
    fi
done
