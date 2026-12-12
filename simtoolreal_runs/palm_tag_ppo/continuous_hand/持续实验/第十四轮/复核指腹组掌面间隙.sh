#!/usr/bin/env bash
set -e
folder=$(cd "$(dirname "$0")" && pwd)
cd "$folder/../.."
remote_dir=simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
cases=()
for seed in 418357 763419; do
    stem="fusion_padmodel14_1_$seed"
    until ssh -o BatchMode=yes -o ConnectTimeout=8 3090 "test -s $remote_dir/run/$stem.json"; do sleep 30; done
    ssh 3090 "source /tmp/lc_gmh15/environment.sh && cd ~/$remote_dir && python palm_success_poses.py run/$stem.json --conditions cycle_0_pad_quantized cycle_1_combined cycle_1_pad_quantized"
    rsync -a "3090:$remote_dir/run/${stem}_successful_poses.npz" "$folder/"
    rsync -a "3090:$remote_dir/run/$stem.json" "$folder/"
    ../../../.venv/bin/python palm_mesh_review.py "$folder/${stem}_successful_poses.npz"
    cases+=("$folder/$stem.json")
    ../../../.venv/bin/python pad_clearance_compare.py "$folder/指腹组全程避掌复核.json" "${cases[@]}"
done
