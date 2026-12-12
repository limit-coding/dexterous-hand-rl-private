#!/usr/bin/env bash
set -e
source a800_env.sh
export OPENBLAS_NUM_THREADS=1 GMH15_PAD_SEPARATE=1
export GMH15_PAD_ASSETS="$spin_root/physics/assets/gmh15"
export PYTHONPATH="$PWD/padmaterial16_src:$PWD:${PYTHONPATH:-}"
case "$1" in
    smoke) export CUDA_VISIBLE_DEVICES=5; specs=('749328 6 210');;
    verify)
        export CUDA_VISIBLE_DEVICES=4
        while [[ ! -s run/fusion_entryblend13_894136.json ]]; do sleep 30; done
        specs=('319784 144 3000' '864295 144 3000');;
    *) exit 2;;
esac
for spec in "${specs[@]}"; do
    read -r seed n steps <<< "$spec"
    out="fusion_padmaterial16_$seed"
    if [[ ! -s "run/$out.json" ]]; then
        python padmaterial16_src/pad_material_trial.py --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
    if ((steps==3000)); then
        python padmaterial16_src/palm_success_poses.py "run/$out.json" --conditions pad_8_palm_on pad_8_palm_off pad_4_palm_on pad_4_palm_off
    fi
done
