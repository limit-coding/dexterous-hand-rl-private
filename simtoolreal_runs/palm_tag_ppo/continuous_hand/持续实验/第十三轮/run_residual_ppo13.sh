#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export CUDA_VISIBLE_DEVICES=3 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
while [[ ! -s run/fusion_sharedloop12_295314.json ]]; do sleep 15; done
entry=residualppo13_src/shared_loop_ppo.py
prefix=fusion_residualppo13
for i in 1 2; do
    python "$entry" --mode fit --prefix "${prefix}_smoke" --iteration "$i" --n 8 --steps 150 --seed "$((730341+i))" --out "${prefix}_smoke_$i"
done
for i in $(seq 1 20); do
    out="${prefix}_train_$i"
    ck=$(printf 'run/%s_iter%02d.pt' "$prefix" "$i")
    if [[ ! -s "run/$out.json" || ! -s "$ck" ]]; then
        steps=500
        if ((i>10)); then steps=1000; fi
        python "$entry" --mode fit --iteration "$i" --prefix "$prefix" --n 192 --steps "$steps" --seed "$((671294+i*131))" --out "$out"
    fi
done
python "$entry" --mode select --prefix "$prefix" --n 112 --steps 1000 --seed 316852 --out "${prefix}_select"
for seed in 492713 857329; do
    python "$entry" --mode validate --prefix "$prefix" --n 160 --steps 3000 --seed "$seed" --out "${prefix}_$seed"
done
