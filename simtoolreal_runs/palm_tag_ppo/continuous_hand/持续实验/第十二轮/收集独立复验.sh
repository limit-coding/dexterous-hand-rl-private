#!/usr/bin/env bash
set -e
folder=$(cd "$(dirname "$0")" && pwd)
cd "$folder/../.."
python=../../../.venv/bin/python
host=$1
kind=$2
remote_dir=simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
if [[ $host == a800 ]]; then
    remote_dir=/fs/fast/u2024000985/Tao/dextrous/gmh15_cube/spin_hand_60/palm_tag_ppo/continuous_hand
fi
case "$kind" in
    clockhandoff12) seeds=(624751 958162);;
    cyclespeed12) seeds=(375842 814732);;
    sharedloop12) seeds=(619842 295314);;
    sdkholdout12) seeds=(428637 764285);;
    incoming11) seeds=(832569 357194); folder="$folder/../第十一轮";;
    *) exit 2;;
esac
base="fusion_$kind"
paths=()
for seed in "${seeds[@]}"; do
    name="${base}_$seed"
    dest="$folder/$name.json"
    while ! ssh -o BatchMode=yes -o ConnectTimeout=8 "$host" "test -s $remote_dir/run/$name.json"; do sleep 45; done
    rsync -a "$host:$remote_dir/run/$name.json" "$folder/"
    "$python" constrained_stroke_results.py "$dest"
    if [[ $kind == cyclespeed12 ]]; then
        ssh 3090 "source /tmp/lc_gmh15/environment.sh && cd ~/$remote_dir && OPENBLAS_NUM_THREADS=1 python cycle_motion_review.py run/$name.json"
        rsync -a "$host:$remote_dir/run/${name}_motion.json" "$folder/"
    fi
    paths+=("$dest")
done
if [[ "$kind" != clockhandoff12 && "$kind" != sdkholdout12 ]]; then
    for stage in fit select; do
        rsync -a "$host:$remote_dir/run/${base}_$stage.json" "$folder/"
    done
fi
"$python" pool_constrained_trials.py --seeds "${seeds[@]}" "$folder/${base}_pooled.json" "${paths[@]}"
