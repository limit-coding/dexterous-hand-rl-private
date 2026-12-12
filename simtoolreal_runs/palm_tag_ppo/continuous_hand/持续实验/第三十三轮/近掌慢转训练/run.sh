#!/usr/bin/env bash
set -e
source a800_env.sh
export CUDA_VISIBLE_DEVICES="${GMH15_SLOWPALM_GPU:-1}" OPENBLAS_NUM_THREADS=1 GMH15_PAD_SEPARATE=1 GMH15_PAD_ASSETS="$spin_root/physics/assets/gmh15"
export PYTHONPATH="$PWD/slowpalm33_src:$PWD/early27_src:$PWD/guard23_src:$PWD/late21_src:$PWD/spawn18_src:$PWD/fixture17_src:$PWD/padmaterial16_src:$PWD/surfaceprobe19_src:$PWD:$PYTHONPATH"
if [[ ! -s run/fusion_slowpalm33_coupon.json ]]; then python slowpalm33_src/calibrate.py; fi
fit(){
    local family=$1 b=$2 it=$3 seed=$4 n=$5 steps=$6
    local base=${family}_${b}
    local out=${base}_train_${it}
    if [[ ! -s run/$out.json ]]; then
        python slowpalm33_src/train.py --mode fit --domain normal --branch "$b" --prefix "$base" --iteration "$it" --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
}
for b in ordinary near_slow; do fit fusion_slowpalm33_smoke "$b" 1 318956 32 650; done
if [[ ! -s run/fusion_slowpalm33_smoke_check.json ]]; then
    python slowpalm33_src/train.py --mode validate --domain high --branch compare --prefix fusion_slowpalm33_smoke --final-iteration 1 --n 12 --steps 650 --seed 256784 --out fusion_slowpalm33_smoke_check
fi
for it in 1 2 3 4 5 6; do
    for b in ordinary near_slow; do fit fusion_slowpalm33 "$b" "$it" "$((583267+it*223))" 128 1500; done
done
for spec in '462915 A' '794628 B'; do
    read -r seed lab <<< "$spec"
    for domain in normal high; do
        out=fusion_slowpalm33_${lab}_$domain
        if [[ ! -s run/$out.json ]]; then
            python slowpalm33_src/train.py --mode validate --domain "$domain" --branch compare --prefix fusion_slowpalm33 --final-iteration 6 --n 128 --steps 3000 --seed "$seed" --out "$out"
        fi
        python early27_src/gates.py "run/$out.json"
        python padmaterial16_src/palm_success_poses.py "run/$out.json" --conditions reference ordinary near_slow
        python slowpalm33_src/ground_check.py "run/$out.json"
        python slowpalm33_src/still.py "run/$out"
    done
done
