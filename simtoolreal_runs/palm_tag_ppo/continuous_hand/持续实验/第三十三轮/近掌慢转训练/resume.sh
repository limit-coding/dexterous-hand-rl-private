#!/usr/bin/env bash
set -eu
exec 8>run/fusion_slowpalm33_resume.lock
flock -n 8 || exit 0
while :; do
    card=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits |
        awk -F, '($1==1 || $1==4) && $2+0>16000 && $3+0<85 {if ($2+0>best) {best=$2+0; id=$1}} END {if (best) print id}')
    if [[ -z "$card" ]]; then sleep 45; continue; fi
    attempt=$(mktemp run/fusion_slowpalm33_attempt.XXXXXX)
    echo "Resuming unfinished stages on A800 card $card, log $attempt"
    if GMH15_SLOWPALM_GPU="$card" bash slowpalm33_src/run.sh > "$attempt" 2>&1; then exit 0; fi
    if tail -n 100 "$attempt" | grep -Eiq 'out of memory|CUDA_ERROR_OUT_OF_MEMORY'; then
        echo "GPU memory unavailable; saved stages will be reused"
        sleep 45
    else
        tail -n 24 "$attempt"
        exit 1
    fi
done
