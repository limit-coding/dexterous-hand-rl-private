#!/usr/bin/env bash
set -eo pipefail
source /tmp/lc_gmh15/environment.sh
cd "$(dirname "$0")"
for epoch in $(seq 28600 200 30000); do
    path="checks/$epoch"
    until test -s "$path/score.json"; do sleep 30; done
    if python - "$path/score.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))['rows'][0]
sys.exit(0 if r['passed']>=80 and r['tested']==100 else 1)
PY
    then
        python evaluate.py run/runs/00_GMH15CubeV2_measured7_s0/config.yaml "$path/model.pth" baseline.json "$path/confirmation.json" --seed "$((930000+epoch))" --trials 100 --trace > "$path/confirmation.log" 2>&1
        if python -c 'import sys,json; sys.exit(int(json.load(open(sys.argv[1]))["rows"][0]["passed"]<80))' "$path/confirmation.json"; then
            echo "$epoch" > verified_epoch.txt
            break
        fi
    fi
done
