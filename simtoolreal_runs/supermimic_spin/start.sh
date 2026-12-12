#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
work=$PWD
role=$1
case "$role" in train|assess) ;; *) exit 2;; esac
[[ ! -e "$work/PAUSED" && ! -s "$work/run/VERIFIED.json" ]] || exit 0
exec 9>"$role.lock"
flock -n 9 || exit 0
source /tmp/lc_gmh15/environment.sh
export CUDA_VISIBLE_DEVICES=$2
cd "$work"
exec python -u "$role.py"
