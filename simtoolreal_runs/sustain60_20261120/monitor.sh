#!/usr/bin/env bash
set -eo pipefail
source /tmp/lc_gmh15/environment.sh
set -u
work=$(cd "$(dirname "$0")" && pwd)
run="$work/run/runs/00_GMH15CubeV2_measured7_s0"
pid=$(cat "$work/trainer.pid")
for epoch in $(seq 28600 200 30400); do
    out="$work/checks/$epoch"
    mkdir -p "$out"
    while :; do
        if [[ "$epoch" = 30400 && -f "$work/run/DONE" ]]; then
            files=("$run"/nn/*ep_30400_rew__*.pth)
            cp "${files[0]}" "$out/model.pth"
            break
        fi
        current=$(awk '/epoch +: [0-9,]+ \/ 30,400/{gsub(",","",$3);n=$3}END{print n+0}' "$work/run/train.log")
        if ((current>epoch)) && [[ -s "$run/last/model.pth" ]]; then
            cp "$run/last/model.pth" "$out/model.pth"
            break
        fi
        if ! kill -0 "$pid" 2>/dev/null && [[ ! -f "$work/run/DONE" ]]; then echo "Training exited. See launcher.log and run/train.log"; exit 1; fi
        sleep 20
    done
    actual=$(python -c 'import torch,sys; print(torch.load(sys.argv[1],map_location="cpu")[0]["epoch"])' "$out/model.pth")
    if [[ "$actual" != "$epoch" ]]; then echo "Snapshot mismatch: expected $epoch, got $actual" >&2; exit 1; fi
    for attempt in 1 2 3; do
        if CUDA_VISIBLE_DEVICES=5 python "$work/evaluate.py" "$run/config.yaml" "$out/model.pth" "$out/trace.npz" --tilt-deg 5 >"$out/evaluate.log" 2>&1; then break; fi
        if [[ "$attempt" = 3 ]]; then exit 1; fi
        sleep 15
    done
    python "$work/score.py" "$out/trace.npz" "$epoch" > "$out/score.tmp"
    mv "$out/score.tmp" "$out/score.json"
    cat "$out/score.json" >> "$work/scores.jsonl"
done
