#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export PYTHONPATH="$PWD/fingermat20_src:$PYTHONPATH"
for spec in '692743 8 210 smoke' '716823 128 3000 A' '249681 128 3000 B'; do
    read -r seed n steps label <<< "$spec"
    out="fusion_fingermat20_$label"
    if [[ ! -s "run/$out.json" ]]; then
        python fingermat20_src/finger_trial.py --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
    if [[ $steps == 3000 ]]; then
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions pad8_shell8 pad1_shell8 pad8_shell1 pad1_shell1
    fi
done
