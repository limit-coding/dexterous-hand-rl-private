#!/usr/bin/env bash
set -e
source surface19_src/env.sh
export CUDA_VISIBLE_DEVICES=5
export PYTHONPATH="$PWD/observer23_src:$PWD/fingermat20_src:$PYTHONPATH"
for spec in '536419 6 210 smoke' '835217 96 3000 fit' '467392 64 3000 A' '751863 64 3000 B'; do
    read -r seed n steps label <<< "$spec"
    out="fusion_observer23_$label"
    if [[ $label != smoke ]]; then
        while [[ ! -s run/fusion_support20_284963.json ]]; do sleep 15; done
    fi
    extra=()
    if [[ $label == smoke || $label == fit ]]; then extra+=(--no-vector); fi
    if [[ ! -s "run/$out.json" ]]; then
        python observer23_src/observe.py --seed "$seed" --n "$n" --steps "$steps" --out "$out" "${extra[@]}"
    fi
    if [[ ! -s "run/${out}_past2.npz" ]]; then python observer23_src/prepare.py "run/$out"; fi
done
