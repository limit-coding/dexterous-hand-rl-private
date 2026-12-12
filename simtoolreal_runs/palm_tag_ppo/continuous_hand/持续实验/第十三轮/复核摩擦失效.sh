#!/usr/bin/env bash
set -eu
source a800_env.sh
export OPENBLAS_NUM_THREADS=1
for seed in 387416 519284; do
    base="run/fusion_cyclefriction13_$seed"
    while [[ ! -s "$base.json" ]]; do sleep 20; done
    python -u cycletransfer13_src/bus_first_loss.py "$base.json"
done
python cycletransfer13_src/cycle_loss_intervals.py run/fusion_cyclefriction13_intervals.json run/fusion_cyclefriction13_387416.json run/fusion_cyclefriction13_519284.json
