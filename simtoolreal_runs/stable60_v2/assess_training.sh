#!/usr/bin/env bash
set -eo pipefail
source /tmp/lc_gmh15/environment.sh
set -u
stage=$(cd "$(dirname "$0")" && pwd)
cd "$stage"
dir=run/runs/00_GMH15CubeV2_measured7_s0
for epoch in $(seq 28600 200 30000); do
    snapshot="checks/$epoch"
    mkdir -p "$snapshot"
    while true; do
        latest=$(awk '/epoch +: [0-9,]+ \/ 30,000/{gsub(",","",$3); n=$3}END{print n+0}' run/train.log)
        if [[ "$epoch" = 30000 && -f run/DONE ]]; then
            cp "$dir"/nn/*ep_30000_*.pth "$snapshot/model.pth"
            break
        elif ((latest>epoch && latest<epoch+200)) && [[ -s "$dir/last/model.pth" ]]; then
            cp "$dir/last/model.pth" "$snapshot/model.pth"
            break
        elif ((latest>=epoch+200)); then
            echo "Missed checkpoint $epoch" >&2; exit 1
        fi
        kill -0 "$(cat trainer.pid)" || exit 2
        sleep 20
    done
    python - "$snapshot/model.pth" "$epoch" <<'PY'
import sys,torch
assert torch.load(sys.argv[1],map_location="cpu")[0]["epoch"]==int(sys.argv[2])
PY
    for try in 1 2 3; do
        if python evaluate.py "$dir/config.yaml" "$snapshot/model.pth" baseline.json "$snapshot/score.json" --seed 320711 --trials 100 >"$snapshot/eval.log" 2>&1; then break; fi
        [[ "$try" != 3 ]] || exit 1
        sleep 10
    done
done
