"""Extract complete first late low-motion interval for each flagged trial."""
import json,sys
from pathlib import Path
import numpy as np
stem=Path(sys.argv[1])
q=json.loads(stem.with_name(stem.name+'_quiet.json').read_text())
arms=[];trials=[];positions=[];ticks=[]
with np.load(str(stem)+'_trace.npz') as z:
    layout=z['layout']
    pose=z['pose']
    for a,group in enumerate(q['trials']):
        for j,row in enumerate(group):
            if row['late_any']:
                tick=round(50*row['late_first_start_s'])
                assert tick>=500 and tick%5==0
                arms.append(q['names'][a]);trials.append(j);ticks.append(tick)
                positions.append(pose[tick-1:tick+100,layout[a,j]])
np.savez_compressed(str(stem)+'_quiet_poses.npz',seed=q['seed'],arms=np.array(arms,dtype='U16'),trials=trials,
                    ticks=ticks,pose=np.asarray(positions,dtype=np.float32).reshape(-1,101,7))
