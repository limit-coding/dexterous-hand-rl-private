#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
work=$PWD
role=$1
case "$role" in
    train) export CUDA_VISIBLE_DEVICES=5 ;;
    assess) export CUDA_VISIBLE_DEVICES=2 ;;
    *) exit 2 ;;
esac
# Keep the lock inherited by children so a watchdog tick cannot overlap recovery.
exec 9>"$work/$role.lock"
flock -n 9 || exit 0
source /tmp/lc_gmh15/environment.sh
cd "$work"
echo "$(date --iso-8601=seconds) starting $role"
exec python -u worker.py "$role"
