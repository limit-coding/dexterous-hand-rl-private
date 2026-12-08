#!/usr/bin/env bash
set -euo pipefail
# Run from the synchronized workspace on A800. Outputs are unique per launch.
cd "$(dirname "$0")/.."
baseline=/fs/fast/u2024000985/Lv/gmh15-dex-supermimic-20261106
export PYTHONPATH="$PWD:$baseline/vendor_compat"
export WARP_CACHE_PATH="$PWD/runs/cube_rl/cache/warp"
export XDG_CACHE_HOME="$PWD/runs/cube_rl/cache"
export MUJOCO_GL=egl PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES="${CUBE_GPU:-4}"
python_bin="$baseline/.venv/bin/python"
run_root="${1:?provide a unique output directory}"
mkdir -p "$run_root"
for control in tendon7 measured7 independent15; do
  "$python_bin" - "$control" "$run_root" <<'PY'
import json, pathlib, sys
config = json.loads(pathlib.Path('config/cube_rl/pilot.json').read_text())
config['env']['scene']['control'] = sys.argv[1]
(pathlib.Path(sys.argv[2]) / (sys.argv[1] + '.json')).write_text(json.dumps(config, indent=2))
PY
  "$python_bin" -m cube_rl.train "$run_root/$control.json" "$run_root/$control" \
    > "$run_root/$control.log" 2>&1
  "$python_bin" -m cube_rl.evaluate "$run_root/$control/initial.pt" "$run_root/${control}_initial" \
    > "$run_root/${control}_initial.log" 2>&1
  "$python_bin" -m cube_rl.evaluate "$run_root/$control/final.pt" "$run_root/${control}_eval" \
    > "$run_root/${control}_eval.log" 2>&1
  "$python_bin" -m cube_rl.evaluate "$run_root/$control/final.pt" "$run_root/${control}_hold" --zero-action \
    > "$run_root/${control}_hold.log" 2>&1
done
touch "$run_root/DONE"
