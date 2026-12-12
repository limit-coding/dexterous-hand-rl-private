#!/usr/bin/env bash
# One bounded 3090 follow-up, starting at the original run's final checkpoint.
set -eo pipefail
source /tmp/lc_gmh15/environment.sh
set -u
cd "$SIMTOOLREAL_ROOT"
export CUDA_VISIBLE_DEVICES=5
parent=artifacts/3090/spinX
child=artifacts/3090/spinX_delta020_ep32000
run=runs/00_GMH15CubeV2_measured7_s0
exec 9>runs3090/spinX_delta020_ep32000.lock
flock -n 9
if [[ -e "$child" ]]; then
    echo "Output directory already exists: $child" >&2
    exit 1
fi
echo "Waiting for spinX epoch 30000 on GPU 5"
while [[ ! -f "$parent/DONE" ]]; do
    if [[ "$(readlink "/proc/${1:?pass the parent trainer PID}/cwd" || true)" != "$PWD/$parent" ]]; then
        sleep 5
        [[ -f "$parent/DONE" ]] || { echo "Parent exited before DONE" >&2; exit 1; }
        break
    fi
    sleep 45
done

final_checkpoint() {
    local matches=("$1/$run/nn/"*"_ep_${2}_rew__"*.pth)
    [[ ${#matches[@]} == 1 && -s "${matches[0]}" ]] || return 1
    printf '%s\n' "${matches[0]}"
}
evaluate() {
    python evaluate_gmh.py --config "$1/$run/config.yaml" --checkpoint "$2" --output "$3" >"$3/evaluate.log" 2>&1
    python rotation_metrics.py "$3/trajectory.npz" 1 0 0 | tee "$3/rotation.txt"
}
initial=$(final_checkpoint "$parent" 30000)
mkdir -p "$child/parent_eval"
evaluate "$parent" "$initial" "$child/parent_eval"
bash runs3090/run.sh 5 spinX_delta020_ep32000 "$initial" 32000 \
    task.env.targetDegrees=15 task.env.holdSteps=1 +task.env.goalRequireStill=false \
    +task.env.axisSpinScale=100 +task.env.spinMaxRate=3.0 +task.env.spinPositionRadius=0.02 \
    '+task.env.goalAxis=[1,0,0]' task.env.actionDelta=0.020
[[ -f "$child/DONE" ]]
final=$(final_checkpoint "$child" 32000)
mkdir -p "$child/final_eval"
evaluate "$child" "$final" "$child/final_eval"
backup="$HOME/simtoolreal-gmh15-3090/backup/3090/spinX_delta020_ep32000"
mkdir -p "$backup/$run/nn"
rsync -a "$child/parent_eval" "$child/final_eval" "$child/launch.json" "$child/DONE" "$backup/"
rsync -a "$final" "$backup/$run/nn/"
rsync -a "$child/$run/config.yaml" "$backup/$run/"
echo "Finished and backed up the two evaluations and the fine-tuned policy"
