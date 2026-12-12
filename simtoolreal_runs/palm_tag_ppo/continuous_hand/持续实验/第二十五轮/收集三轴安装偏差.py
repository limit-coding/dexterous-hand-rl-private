from pathlib import Path
import json
import subprocess
import sys
import time
from zipfile import BadZipFile
import numpy as np

folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[1]))
from pool_constrained_trials import pool
from pad_clearance_compare import evaluate
from palm_mesh_review import analyze
from 收集三轴控制 import remote, save, sha

seeds=[176248,598713]
paths=[folder/f'fusion_frame25_{label}.json' for label in 'AB']
def review():
    subprocess.run(['rsync','-az','-e','ssh -o ConnectTimeout=8 -o BatchMode=yes',
        '--include=fusion_frame25*.json','--include=fusion_frame25*_successful_poses.npz',
        '--include=fusion_frame25*_initial.npz','--exclude=*',remote,str(folder)+'/'],check=True,timeout=220)
    for p in paths:
        z=p.with_name(p.stem+'_successful_poses.npz')
        if z.exists() and not z.with_name(z.stem+'_clearance.json').exists():
            analyze(z)
    if not all(p.exists() for p in paths):
        return
    for path,seed in zip(paths,seeds):
        data=json.loads(path.read_text())
        assert data['seed']==seed and data['degrees']==[0,0,15,-15] and data['finger_rotation_axes']==[0,1,2,0,1]
        assert data['max_magnitude_change']<1.e-5 and data['vector_magnitude_max_error']<2.e-5
        assert data['shift_mm']==[-.6,6.6,5.1] and data['input_calls']==2376
        for i,row in enumerate(data['rows']):
            src=row['source']
            assert src['iteration']==4 and sha(folder/src['file'])==src['sha256']
            assert row['direction_supplied']==bool(i) and src['file']=='fusion_vectorppo25_'+('direction' if i else 'magnitude')+'_iter04.pt'
        with np.load(path.with_name(path.stem+'_initial.npz')) as z:
            assert int(z['seed'])==seed
            for key in ['pose','joints']:
                x=z[key]
                np.testing.assert_array_equal(x,np.broadcast_to(x[0],x.shape))
    summary=pool(paths,seeds)
    save('三轴安装偏差两批.json',summary)
    if all(p.with_name(p.stem+'_successful_poses_clearance.json').exists() for p in paths):
        names=[r['condition'] for r in summary['rows']]
        pairs=[(c['left'],c['right']) for c in summary['contrasts']]
        save('三轴安装偏差避掌两批.json',evaluate(paths,names,pairs))


if __name__=='__main__':
    # The frame batch follows both control batches. Start copying only when the weights exist locally.
    while not (folder/'三轴安装偏差避掌两批.json').exists():
        if (folder/'fusion_vectorppo25_direction_iter04.pt').exists():
            try:
                review()
            except (subprocess.SubprocessError,BadZipFile,EOFError,json.JSONDecodeError) as exc:
                print(exc,flush=True)
        time.sleep(60)
