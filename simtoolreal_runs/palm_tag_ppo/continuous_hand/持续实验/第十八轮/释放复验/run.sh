#!/usr/bin/env bash
set -e
machine=$1
if [[ $machine == a800 ]]; then
    source a800_env.sh
    export GMH15_PAD_ASSETS="$spin_root/physics/assets/gmh15"
    export PYTHONPATH="$PWD/spawn18_src:$PWD/fixture17_src:$PWD/padmaterial16_src:$PWD:${PYTHONPATH:-}"
    specs=('select 476158 160 1000 select' 'validate 758246 192 3000 A' 'validate 294671 192 3000 B' 'validate 964832 128 9000 longA')
elif [[ $machine == 3090 ]]; then
    source /tmp/lc_gmh15/environment.sh
    cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
    export GMH15_PAD_ASSETS=/tmp/lc_gmh15/code/assets/gmh15
    export SPIN_CONFIG=~/simtoolreal-gmh15-3090/stable60_v2/run/runs/00_GMH15CubeV2_measured7_s0/config.yaml
    export PYTHONPATH="$PWD/spawn18_src:$PWD/padppo15_src:$PWD/scanpad15_src:$PWD/padmodel14_src:$PWD/slowcycle13_src:$PWD/residualppo13_src:$PWD:${PYTHONPATH:-}"
    while [[ ! -s run/fusion_clearppo15_965328.json ]]; do sleep 30; done
    specs=('validate 618273 128 9000 longB')
else
    exit 2
fi
export CUDA_VISIBLE_DEVICES=5 GMH15_PAD_SEPARATE=1 OPENBLAS_NUM_THREADS=1
tag="fusion_spawnfixture18_air_$machine"
if [[ ! -s run/${tag}_probe_verified.json ]]; then
    python spawn18_src/spawn_fixture.py --mode air --seed 348275 --n 6 --steps 210 --out "$tag"
    python spawn18_src/check_air.py "run/${tag}_probe.npz"
fi
if [[ $machine == 3090 ]]; then
    while [[ ! -s run/fusion_spawnfixture18_select.json || ! -s run/fusion_clearppo15_965328.json ]]; do sleep 30; done
fi
for spec in "${specs[@]}"; do
    read -r mode seed n steps label <<< "$spec"
    out="fusion_spawnfixture18_$label"
    if [[ ! -s "run/$out.json" ]]; then
        python spawn18_src/spawn_fixture.py --mode "$mode" --seed "$seed" --n "$n" --steps "$steps" --out "$out"
    fi
    if [[ $mode == validate ]]; then
        selected=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["rows"][1]["condition"])' "run/$out.json")
        case "$machine" in
            a800) audit=padmaterial16_src/palm_success_poses.py;;
            3090) audit=scanend16_src/palm_success_poses.py;;
        esac
        python "$audit" "run/$out.json" --conditions nominal "$selected"
    fi
done
