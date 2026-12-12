#!/usr/bin/env bash
set -e
source a800_env.sh
export CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 GMH15_PAD_SEPARATE=1 GMH15_PAD_ASSETS="$spin_root/physics/assets/gmh15"
export PYTHONPATH="$PWD/early27_src:$PWD/guard23_src:$PWD/late21_src:$PWD/spawn18_src:$PWD/fixture17_src:$PWD/padmaterial16_src:$PWD/surfaceprobe19_src:$PWD:$PYTHONPATH"
fit(){
    b=$1 prefix=$2 it=$3 seed=$4 n=$5
    out="${prefix}_train_$it"
    if [[ ! -s "run/$out.json" ]]; then
        python early27_src/start.py --mode fit --branch "$b" --prefix "$prefix" --iteration "$it" --seed "$seed" --n "$n" --steps 230 --out "$out"
    fi
}
for b in ordinary entry; do fit "$b" "fusion_start27_smoke_$b" 1 713429 24; done
if [[ ! -s run/fusion_start27_smoke_check.json ]]; then
    python early27_src/start.py --mode validate --branch compare --final-iteration 1 --prefix fusion_start27_smoke --seed 251893 --n 8 --steps 400 --out fusion_start27_smoke_check
fi
for i in 1 2 3 4 5 6; do
    for b in ordinary entry; do fit "$b" "fusion_start27_$b" "$i" "$((639274+i*183))" 192; done
done
for spec in '612853 A' '384716 B'; do
    read -r seed label <<< "$spec"
    out="fusion_start27_$label"
    if [[ ! -s "run/$out.json" ]]; then
        python early27_src/start.py --mode validate --branch compare --final-iteration 6 --prefix fusion_start27 --seed "$seed" --n 160 --steps 3000 --out "$out"
    fi
    python early27_src/gates.py "run/$out.json"
    python padmaterial16_src/palm_success_poses.py "run/$out.json" --conditions pad50_base pad50_ordinary pad50_entry
done
