#!/usr/bin/env bash
set -e
source /fs/fast/u2024000985/Tao/dextrous/gmh15_cube/spin_hand_60/palm_tag_ppo/continuous_hand/a800_env.sh
export CUDA_VISIBLE_DEVICES=4 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/incoming11b_src:$PWD:${PYTHONPATH:-}"
python - <<'PY'
from inspect import signature
from pathlib import Path
import sys
sys.path.insert(0,str(Path('incoming11b_src').resolve()))
from paired_handoff import verify_full_trace
from common import score,np
assert len(signature(verify_full_trace).parameters)==4
center=np.array([0,0,.3])
pose=np.zeros((3000,1,7));pose[:,:,:3]=center;pose[:,:,6]=1.
v=score(np.zeros((3000,1)),np.array([False]),np.array([False]),np.array([True]))
verify_full_trace(pose,center,v,None)
PY
for seed in 832569 357194; do
    out="fusion_incoming11_$seed"
    if [[ ! -s "run/$out.json" ]]; then
        python incoming11b_src/incoming_stroke.py --mode validate --seed "$seed" --n 160 --steps 3000 --previous fusion_incoming11_select --out "$out"
    fi
done
