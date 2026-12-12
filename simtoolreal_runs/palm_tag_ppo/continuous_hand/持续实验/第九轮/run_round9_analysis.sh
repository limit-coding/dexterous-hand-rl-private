#!/usr/bin/env bash
set -e
source /tmp/lc_gmh15/environment.sh
cd ~/simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand
export OPENBLAS_NUM_THREADS=1
for ((i=0;i<360;i++)); do
    if [[ ! -s run/fusion_stall_recovery9_effects.json && -s run/fusion_stall_recovery9.json ]]; then
        python stall_recovery_results.py run/fusion_stall_recovery9.json
    fi
    if [[ ! -s run/fusion_late_sensing9_effects.json ]] && grep -q 'trials,passed,drops' run/fusion_late_sensing9.log; then
        python late_detector_audit.py run/fusion_late_sensing9.npz run/fusion_steady_detector8.json run/fusion_late_sensing9_effects.json
    fi
    for v in 1 2; do
        src="run/fusion_height9_test${v}"
        if [[ ! -s "${src}_effects.json" && -s "${src}.json" ]]; then
            python height_stroke_results.py "${src}.json"
        fi
    done
    if [[ -s run/fusion_stall_recovery9_effects.json && -s run/fusion_late_sensing9_effects.json && -s run/fusion_height9_test2_effects.json ]]; then exit 0; fi
    sleep 15
done
exit 1
