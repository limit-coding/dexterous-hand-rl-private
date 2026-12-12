#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export OPENBLAS_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=0
# The dataset producer logs the per-trial counts only after closing each recording.
for ((i=0; i<180; i++)); do
    if [[ $(grep -c 'trials,passed,drops' run/fusion_steady_sensing8.log) -ge 2 ]]; then break; fi
    sleep 10
done
[[ $(grep -c 'trials,passed,drops' run/fusion_steady_sensing8.log) -ge 2 ]]
python fit_steady_stall.py run/fusion_steady_sensing_fit8.npz run/fusion_steady_sensing_test8.npz run/fusion_steady_detector8.json
if python - <<'PY'
import json
r=json.load(open('run/fusion_steady_detector8.json'))['test']
print('Detector gate', r, flush=True)
raise SystemExit(not(r['stall_trials'] and r['clean_full_successes'] and r['detected'] >= .5*r['stall_trials'] and r['clean_with_false_alert'] <= .10*r['clean_full_successes']))
PY
then
    python stall_recovery_trial.py --detector fusion_steady_detector8.json --n 1024 --seed 857362 --out fusion_stall_recovery9
else
    echo 'Detector did not pass the held-out threshold, no intervention launched.'
fi
