#!/usr/bin/env bash
set -e
destination=$(cd "$(dirname "$0")" && pwd)
cd "$destination/../.."
runner=../../../.venv/bin/python
remote_dir=simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
base=${1:-fusion_palmtrain12}
case "$base" in
    fusion_palmtrain12) seeds=(731854 489651); label=掌面几何两批复验;;
    fusion_palmgap12) seeds=(573492 285731); label=训练几何间隙两批复验;;
    *) exit 2;;
esac
for stage in fit select; do
    while ! ssh -o BatchMode=yes -o ConnectTimeout=8 3090 "test -s $remote_dir/run/${base}_$stage.json"; do sleep 45; done
    rsync -a "3090:$remote_dir/run/${base}_$stage.json" "$destination/"
done
for seed in "${seeds[@]}"; do
    item="${base}_$seed"
    while ! ssh -o BatchMode=yes -o ConnectTimeout=8 3090 "test -s $remote_dir/run/$item.json"; do sleep 30; done
    ssh 3090 "source /tmp/lc_gmh15/environment.sh && cd ~/$remote_dir && python palm_success_poses.py run/$item.json"
    for file in "$item.json" "${item}_successful_poses.npz"; do
        rsync -a "3090:$remote_dir/run/$file" "$destination/"
    done
    "$runner" palm_mesh_review.py "$destination/${item}_successful_poses.npz"
    "$runner" palm_training_review.py "$destination/${base}_select.json" "$destination/${item}_review.json" "$destination/$item.json"
done
"$runner" palm_training_review.py "$destination/${base}_select.json" "$destination/$label.json" "$destination/${base}_${seeds[0]}.json" "$destination/${base}_${seeds[1]}.json"
