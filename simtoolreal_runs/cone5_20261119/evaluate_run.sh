#!/usr/bin/env bash
set -eo pipefail
source /tmp/lc_gmh15/environment.sh
set -u
base="$HOME/simtoolreal-gmh15-3090/cone5_20261119"
parent=/tmp/lc_gmh15/artifacts/3090/spinX
child="$base/run"
run=runs/00_GMH15CubeV2_measured7_s0
trainer_pid=$1
eval_model() {
    local model_dir=$1 checkpoint=$2 out=$3 gpu=$4
    mkdir -p "$out"
    CUDA_VISIBLE_DEVICES="$gpu" python "$base/scripts/evaluate_steering.py" "$model_dir/$run/config.yaml" "$checkpoint" "$out/probe.npz" --tilt-deg 5 > "$out/eval.log" 2>&1
    python "$base/scripts/summarize_steering.py" "$out" > "$out/summary.log"
}
# Final assessment uses the same inputs, command changes, and seed as the parent.
initial=("$parent/$run/nn/"*ep_30000_rew__*.pth)
eval_model "$parent" "${initial[0]}" "$base/eval_parent" 3
while [[ ! -f "$child/DONE" ]] && kill -0 "$trainer_pid" 2>/dev/null; do sleep 45; done
[[ -f "$child/DONE" ]]
final=("$child/$run/nn/"*ep_32000_rew__*.pth)
eval_model "$child" "${final[0]}" "$base/eval_final" 3
