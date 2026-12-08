#!/usr/bin/env bash
# Launch three from-scratch PPO runs on explicitly assigned A800 devices.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -ne 3 || "$1" == "$2" || "$1" == "$3" || "$2" == "$3" ]]; then
    echo "Usage: $0 GPU0 GPU1 GPU2" >&2
    exit 2
fi
base=/fs/fast/u2024000985/Lv/gmh15-dex-supermimic-20261106
python_bin="$base/.venv/bin/python"
export PYTHONPATH="$PWD:$base/vendor_compat"
export WARP_CACHE_PATH="$PWD/cache/warp" XDG_CACHE_HOME="$PWD/cache"
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
mkdir -p jobs
for seed in 0 1 2; do
    if [[ -e "jobs/seed_$seed" ]]; then
        echo "Output already exists: jobs/seed_$seed" >&2
        exit 1
    fi
done
"$python_bin" - <<'PY'
import json
from pathlib import Path

config = json.loads(Path("config/cube_rl/aero_gmh15_spin.json").read_text())
for seed in range(3):
    config["env"]["seed"] = seed
    Path(f"jobs/seed_{seed}.json").write_text(json.dumps(config, indent=2) + "\n")
PY

run_seed() {
    local seed="$1" gpu="$2" directory="jobs/seed_$1"
    export CUDA_VISIBLE_DEVICES="$gpu"
    printf 'Training seed %s on GPU %s\n' "$seed" "$gpu"
    "$python_bin" -m cube_rl.train "$directory.json" "$directory" || return "$?"
    "$python_bin" -m cube_rl.screen_spin "$directory" || return "$?"
}

pids=()
seed=0
for gpu in "$@"; do
    run_seed "$seed" "$gpu" >"jobs/seed_$seed.log" 2>&1 &
    pids+=("$!")
    printf '%s\t%s\t%s\n' "$seed" "$gpu" "$!" >> jobs/workers.tsv
    seed=$((seed + 1))
done

status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
"$python_bin" - <<'PY'
import json
from pathlib import Path
import shutil

from cube_rl.screen_spin import score

root = Path("jobs")
reports = {}
for path in sorted(root.glob("seed_*/RESULTS.json")):
    reports[path.parent.name] = json.loads(path.read_text())
if not reports:
    raise SystemExit("No seed produced a completed validation report")
best = max(reports, key=lambda name: score(reports[name]["selection"]))
shutil.copyfile(root / best / "best.pt", root / "best.pt")
summary = {"selected_seed": best, "selected": reports[best], "all_seeds": reports}
temporary = root / "RESULTS.tmp"
temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
temporary.replace(root / "RESULTS.json")
print(best, "selected on the selection set", flush=True)
PY
printf '%s\n' "$status" > jobs/EXIT_STATUS
exit "$status"
