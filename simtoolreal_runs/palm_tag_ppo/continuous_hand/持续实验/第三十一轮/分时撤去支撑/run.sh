#!/usr/bin/env bash
set -e
source window31_src/env.sh
for spec in '827654 12 650 smoke' '247963 96 3000 A' '683951 96 3000 B'; do
    read -r seed n steps lab <<< "$spec"
    out=fusion_window31_$lab
    if [[ ! -s run/$out.json ]]; then
        python window31_src/trial.py --n "$n" --steps "$steps" --seed "$seed" --out "$out"
    fi
    if [[ $steps == 3000 ]]; then
        python fixturelong20_src/gates.py "run/$out.json"
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions untouched sham off_start off_after_hold off_after_first off_after_handoff
    fi
done
