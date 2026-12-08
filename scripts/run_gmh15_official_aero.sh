#!/usr/bin/env bash
# Uses the pinned official Playground defaults for the production run.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
gpu="${1:?pass an A800 GPU index}"
mode="${2:-train}"
seed="${3:-1}"
aero=/fs/fast/u2024000985/Lv/aero-playground-20261115
python_bin="$aero/.venv/bin/python"
adapter="$root/adapter/simtoolreal_runs"
cd "$root/playground"
export PYTHONPATH="$PWD"
export CUDA_VISIBLE_DEVICES="$gpu" XLA_PYTHON_CLIENT_PREALLOCATE=false
export MUJOCO_GL=egl PYTHONUNBUFFERED=1
export JAX_COMPILATION_CACHE_DIR="$root/jax_cache"
common=(--env_name=AeroCubeRotateZAxis --domain_randomization --use_tb --seed="$seed" --num_videos=0)

if [[ "$mode" == smoke ]]; then
    "$python_bin" "$adapter/aero_train_shim.py" "${common[@]}" --suffix=gmh15_smoke \
        --num_envs=32 --num_eval_envs=8 --batch_size=16 --num_minibatches=2 \
        --num_timesteps=2560 --episode_length=20 --num_evals=2
    touch "$root/SMOKE_DONE"
    exit 0
fi
if [[ "$mode" != train ]]; then
    echo "Expected smoke or train" >&2
    exit 2
fi

suffix="gmh15_official_s$seed"
"$python_bin" "$adapter/aero_train_shim.py" "${common[@]}" --suffix="$suffix"
touch "$root/TRAINING_DONE"
log_dir=$(find logs -maxdepth 1 -type d -name "*$suffix*" | sort | tail -n 1)
checkpoint=$(find "$log_dir/checkpoints" -mindepth 1 -maxdepth 1 -type d -name '[0-9]*' | sort -V | tail -n 1)
test -d "$checkpoint"
printf '%s\n' "$root/playground/$checkpoint" > "$root/final_checkpoint.txt"

for setting in nominal randomized zero_action; do
    extra=()
    if [[ "$setting" == randomized ]]; then
        extra+=(--domain-randomize)
    elif [[ "$setting" == zero_action ]]; then
        extra+=(--zero-action)
    fi
    "$python_bin" "$adapter/aero_eval.py" --params "$checkpoint" --num-envs 128 --steps 1200 \
        --seed 971111 --output "$root/eval/$setting.json" "${extra[@]}"
done
touch "$root/EVALUATION_DONE"
