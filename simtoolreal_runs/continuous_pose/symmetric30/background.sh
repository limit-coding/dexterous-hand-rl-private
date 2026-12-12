#!/usr/bin/env bash
set -eo pipefail
stage=$(cd "$(dirname "$0")" && pwd)
[[ ! -e "$stage/../PAUSED" ]] || exit 0
role=$1
gpu=$2
case "$role" in train|assess) ;; *) exit 2 ;; esac
exec 9>"$stage/$role.lock"
flock -n 9 || exit 0
source /tmp/lc_gmh15/environment.sh
export CUDA_VISIBLE_DEVICES="$gpu"
cd "$stage"
while true; do
    python -u background.py "$role" || echo "$(date -Is) $role exited"
    sleep 60
done
