from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time
from zipfile import BadZipFile
import numpy as np
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[1]))
from palm_mesh_review import analyze
remote='a800:/fs/fast/u2024000985/Tao/dextrous/gmh15_cube/spin_hand_60/palm_tag_ppo/continuous_hand/run/'
paths=[folder/f'fusion_start27_{k}.json' for k in 'AB']
seeds=[612853,384716]
names=['pad50_base','pad50_ordinary','pad50_entry']
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def review():
    subprocess.run(['rsync','-az','-e','ssh -o ConnectTimeout=8 -o BatchMode=yes',
        '--include=fusion_start27*.json','--include=fusion_start27*_iter*.pt','--include=fusion_start27*_initial.npz',
        '--include=fusion_start27*_successful_poses.npz','--exclude=*',remote,str(folder)+'/'],check=True,timeout=220)
    for p in paths:
        z=p.with_name(p.stem+'_successful_poses.npz')
        if z.exists() and not z.with_name(z.stem+'_clearance.json').exists():
            analyze(z)
    if not all(p.with_name(p.stem+s).exists() for p in paths for s in ['_successful_poses_clearance.json','_gates.json']):
        return
    parent=folder.parent/'第二十二轮/fusion_padtrain22_constant_iter04.pt'
    weights=[parent]
    for b in ['ordinary','entry']:
        prev=parent
        for i in range(1,7):
            t=json.loads((folder/f'fusion_start27_{b}_train_{i}.json').read_text())
            assert t['seed']==639274+i*183 and t['n']==192 and t['steps']==230
            assert t['training']['decision_steps']==40 and t['training']['valid_decisions']>0
            assert t['model_files'][0]['sha256']==sha(prev) and t['rows'][0]['pad_mu']==.5
            assert (max(t['early_bonus_by_start'])>0)==(b=='entry')
            prev=folder/f'fusion_start27_{b}_iter{i:02d}.pt'
        weights.append(prev)
    data=[]
    for p,seed in zip(paths,seeds):
        r=json.loads(p.read_text())
        g=json.loads(p.with_name(p.stem+'_successful_poses_clearance.json').read_text())
        gate=json.loads(p.with_name(p.stem+'_gates.json').read_text())
        assert r['seed']==g['seed']==gate['seed']==seed and r['n']==160 and r['steps']==3000 and r['only_changes_before_seconds']==4.6
        for m,w in zip(r['model_files'],weights,strict=True):
            assert m['file']==w.name and m['sha256']==sha(w)
        with np.load(p.with_name(p.stem+'_initial.npz')) as z:
            for k in ['pose','joints']:
                v=z[k]
                np.testing.assert_array_equal(v,np.broadcast_to(v[0],v.shape))
        rows=[]
        for row,pre,name in zip(r['rows'],gate['rows'],names,strict=True):
            assert row['condition']==pre['condition']==name and row['pad_mu']==.5
            drop=np.array(row['first_drop_tick'])
            slow=np.array(pre['first_slow_end_tick'])
            passed=(drop<0)&~np.asarray(row['invalid'])&(np.array(row['turns'])>=6)&(np.array(row['min2'])>=15)&(np.array(row['last10'])>=1)
            np.testing.assert_array_equal(passed,row['passed'])
            match=np.asarray(g['arms'])==name
            ids=np.asarray(g['trials'],int)[match]
            np.testing.assert_array_equal(np.flatnonzero(passed),np.sort(ids))
            clear=np.zeros(len(passed),bool)
            clear[ids]=np.array(g['minimum_mm'])[match]>1.
            rows.append(dict(passed=passed,hold_and_rotate_4p2=((drop<0)|(drop>210))&(slow>210),
                hold_and_rotate_12=((drop<0)|(drop>600))&(slow>600),dropped=drop>0,strict_clear=clear))
        data.append(rows)
    out={}
    rng=np.random.default_rng(184275)
    for k in data[0][0]:
        arr=[np.array([r[k] for r in d],int) for d in data]
        comparisons=[]
        for a,b in [(1,2),(0,2),(0,1)]:
            delta=[v[b]-v[a] for v in arr]
            draw=sum(rng.choice(d,(12000,len(d))).mean(1) for d in delta)/2
            comparisons.append(dict(left=names[a],right=names[b],delta_pp=float(100*np.mean(delta)),
                                    ci_pp=(np.quantile(draw,[.025,.975])*100).tolist()))
        out[k]=dict(by_seed=[v.sum(1).tolist() for v in arr],counts=sum(v.sum(1) for v in arr).tolist(),paired=comparisons)
    dest=folder/'首拨奖励两批.json'
    tmp=dest.with_suffix('.partial')
    tmp.write_text(json.dumps(dict(seeds=seeds,n_per_policy=320,rows=out,policy_order=names),indent=2,allow_nan=False))
    tmp.replace(dest)
if __name__=='__main__':
    while not (folder/'首拨奖励两批.json').exists():
        try:
            review()
        except (subprocess.SubprocessError,EOFError,BadZipFile,json.JSONDecodeError) as exc:
            print(exc,flush=True)
        time.sleep(65)
