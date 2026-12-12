#!/usr/bin/env bash
set -e
source a800_env.sh
export GMH15_PAD_SEPARATE=1 OPENBLAS_NUM_THREADS=1 GMH15_PAD_ASSETS="$spin_root/physics/assets/gmh15"
export PYTHONPATH="$PWD/fixture17_src:$PWD/padmaterial16_src:$PWD:${PYTHONPATH:-}"
case "$1" in
    smoke) export CUDA_VISIBLE_DEVICES=5; specs=('smoke 528763 6 210 smoke');;
    verify)
        export CUDA_VISIBLE_DEVICES=5
        specs=('select 687419 160 1000 select' 'validate 536819 192 3000 536819' 'validate 918643 192 3000 918643');;
    *) exit 2;;
esac
for spec in "${specs[@]}"; do
    read -r mode seed n steps label <<< "$spec"
    out="fusion_freestart17_$label"
    if [[ ! -s "run/$out.json" ]]; then
        python fixture17_src/fixture_free.py --mode "$mode" --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
    if [[ $mode == validate ]]; then
        selected=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["rows"][1]["condition"])' "run/$out.json")
        python padmaterial16_src/palm_success_poses.py "run/$out.json" --conditions nominal "$selected"
    fi
done
