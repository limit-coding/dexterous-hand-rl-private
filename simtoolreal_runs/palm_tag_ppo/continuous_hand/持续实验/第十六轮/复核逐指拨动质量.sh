#!/usr/bin/env bash
set -e
folder=$(cd "$(dirname "$0")" && pwd)
cd "$folder/../.."
remote_dir=simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
for seed in 684152 927465; do
    stem="fusion_scanpad15_$seed"
    if [[ ! -s "$folder/../第十五轮/${stem}_successful_poses.npz" ]]; then
        ssh 3090 "source /tmp/lc_gmh15/environment.sh && cd ~/$remote_dir && python palm_success_poses.py run/$stem.json --conditions warp_0_scan warp_1_scan"
        rsync -a "3090:$remote_dir/run/${stem}_successful_poses.npz" "$folder/../第十五轮/"
    fi
    ../../../.venv/bin/python palm_mesh_review.py "$folder/../第十五轮/${stem}_successful_poses.npz"
done
../../../.venv/bin/python pad_motion_pairs.py --arms warp_0_scan warp_1_scan "$folder/逐指采样拨动质量.json" "$folder/../第十五轮/fusion_scanpad15_684152.json" "$folder/../第十五轮/fusion_scanpad15_927465.json"
