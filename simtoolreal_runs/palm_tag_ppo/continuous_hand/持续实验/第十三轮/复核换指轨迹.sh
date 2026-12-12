#!/usr/bin/env bash
set -e
folder=$(cd "$(dirname "$0")" && pwd)
cd "$folder/../.."
root=simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
python=../../../.venv/bin/python
paths=()
for seed in 375842 814732; do
    item="fusion_cyclespeed12_$seed"
    until ssh -o BatchMode=yes -o ConnectTimeout=6 3090 "test -s $root/run/$item.json"; do sleep 30; done
    ssh 3090 "source /tmp/lc_gmh15/environment.sh && cd ~/$root && python palm_success_poses.py run/$item.json --conditions cycle_0 cycle_1 && OPENBLAS_NUM_THREADS=1 python cycle_physical_review.py run/$item.json"
    for suffix in .json _successful_poses.npz _shared_motion.json; do
        rsync -a "3090:$root/run/$item$suffix" "$folder/"
    done
    "$python" palm_mesh_review.py "$folder/${item}_successful_poses.npz"
    paths+=("$folder/$item.json")
done
"$python" cycle_physical_review.py "${paths[@]}" --pooled-output "$folder/换指节奏与掌面间隙.json"
