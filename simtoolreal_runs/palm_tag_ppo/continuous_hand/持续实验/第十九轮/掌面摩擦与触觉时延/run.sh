#!/usr/bin/env bash
set -e
source surface19_src/env.sh
while [[ ! -s run/fusion_warning19_432685.json ]]; do sleep 15; done
for spec in '846915 8 210 smoke' '587241 128 3000 A' '369852 128 3000 B'; do
    read -r seed n steps label <<< "$spec"
    stem="fusion_surface19_$label"
    if [[ ! -s run/$stem.json ]]; then
        python surface19_src/study.py --seed "$seed" --n "$n" --steps "$steps" --out "$stem"
    fi
    if [[ $steps == 3000 ]]; then
        python scanend16_src/palm_success_poses.py "run/$stem.json" --conditions palm8_delay0 palm1_delay0 palm8_delay100 palm1_delay100
    fi
done
