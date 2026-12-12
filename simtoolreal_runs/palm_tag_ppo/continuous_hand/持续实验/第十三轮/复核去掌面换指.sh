#!/usr/bin/env bash
set -e
folder=$(cd "$(dirname "$0")" && pwd)
cd "$folder/../.."
runner=../../../.venv/bin/python
remote_dir=simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
paths=()
for seed in 582463 947152; do
    stem="fusion_cyclepalm13_$seed"
    until ssh -o BatchMode=yes -o ConnectTimeout=8 3090 "test -s $remote_dir/run/$stem.json"; do sleep 45; done
    ssh 3090 "source /tmp/lc_gmh15/environment.sh && cd ~/$remote_dir && python palm_success_poses.py run/$stem.json"
    for ext in .json _successful_poses.npz; do rsync -a "3090:$remote_dir/run/$stem$ext" "$folder/"; done
    "$runner" palm_mesh_review.py "$folder/${stem}_successful_poses.npz"
    paths+=("$folder/$stem.json")
    "$runner" palm_training_review.py "$folder/../第十二轮/fusion_cyclespeed12_select.json" "$folder/去掌面对照几何复验.json" "${paths[@]}"
done
