#!/usr/bin/env bash
set -e
source a800_env.sh
export GMH15_PAD_SEPARATE=1 OPENBLAS_NUM_THREADS=1 GMH15_PAD_ASSETS="$spin_root/physics/assets/gmh15"
export PYTHONPATH="$PWD/fixture17_src:$PWD/padmaterial16_src:$PWD:${PYTHONPATH:-}"
case "$1" in
    smoke) export CUDA_VISIBLE_DEVICES=5; specs=('smoke 287534 6 210 smoke');;
    verify)
        export CUDA_VISIBLE_DEVICES=1
        while [[ ! -s run/fusion_matchedcycle14_983257_audit.json ]]; do sleep 30; done
        specs=('select 954823 160 1000 select' 'validate 617932 192 3000 617932' 'validate 384617 192 3000 384617');;
    *) exit 2;;
esac
for spec in "${specs[@]}"; do
    read -r mode seed n steps label <<< "$spec"
    out="fusion_fixture17_$label"
    if [[ ! -s "run/$out.json" ]]; then
        python fixture17_src/fixture_y.py --mode "$mode" --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
    if [[ $mode == validate ]]; then
        python padmaterial16_src/palm_success_poses.py "run/$out.json" --conditions nominal shift_1
    fi
done
