#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export PYTHONPATH="$PWD/fingermat20_src:$PYTHONPATH"
while [[ ! -s run/fusion_fingermat20_B_successful_poses.npz ]]; do sleep 25; done
for spec in '785316 8 210 smoke' '415827 96 3000 A' '863519 96 3000 B'; do
    read -r seed n steps label <<< "$spec"
    out="fusion_padsweep20_$label"
    if [[ ! -s "run/$out.json" ]]; then
        python fingermat20_src/pad_sweep.py --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
    if [[ $steps == 3000 ]]; then
        python scanend16_src/palm_success_poses.py "run/$out.json" --conditions pad8_parent pad8_tuned pad5_parent pad5_tuned pad3_parent pad3_tuned pad1_parent pad1_tuned
    fi
done
