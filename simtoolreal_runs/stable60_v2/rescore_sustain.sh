#!/usr/bin/env bash
set -eo pipefail
source /tmp/lc_gmh15/environment.sh
cd "$(dirname "$0")"
prior=../sustain60_20261120
mkdir -p sustain_checks
for epoch in $(seq 28600 200 30400); do
    while [[ ! -s "$prior/checks/$epoch/score.json" ]]; do sleep 30; done
    python score_trace.py "$prior/checks/$epoch/trace.npz" --old > "sustain_checks/$epoch.tmp"
    mv "sustain_checks/$epoch.tmp" "sustain_checks/$epoch.json"
done
