#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
work=$PWD
[[ ! -e "$work/PAUSED" ]] || exit 0
role=$1
case "$role" in train|assess) ;; *) exit 2;; esac
exec 9>"$work/$role.lock"
flock -n 9 || exit 0
while true; do
    (
        source "$work/host.env"
        source "$runtime"
        export CUDA_VISIBLE_DEVICES="$train_gpu"
        if [[ "$role" == assess ]]; then export CUDA_VISIBLE_DEVICES="$eval_gpu"; fi
        if [[ -d "$work/code" ]]; then export PYTHONPATH="$work/code:$work/code/rl_games:$PYTHONPATH"; fi
        cd "$work"
        exec python -u service.py "$role"
    ) || echo "$(date -Is) $role failed, retrying in 60s"
    sleep 60
done
