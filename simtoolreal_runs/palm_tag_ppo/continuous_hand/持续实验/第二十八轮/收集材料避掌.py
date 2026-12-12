"""Audit frozen policies, measured timing, friction readback and paired outcomes on independent runs."""
import json
from pathlib import Path
import subprocess
import sys
import time
from zipfile import BadZipFile
import numpy as np

folder = Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[1]))
from palm_mesh_review import analyze
from pad_clearance_compare import evaluate


base = 'simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/'
remote = '3090:'+base+'run/'
names = ['reference_scan','continued_scan','guard_scan']
seeds = [497612,821374]
paths = [folder/f'fusion_guardmaterial28_{lab}.json' for lab in 'AB']
def sync(flags, src, dest):
    subprocess.run(['rsync','-az','-e','ssh -o ConnectTimeout=8 -o BatchMode=yes',*flags,src,str(dest)+'/'],
                   check=True,timeout=230)
def inspect():
    sync(['--include=fusion_guardmaterial28*.json','--include=fusion_guardmaterial28*_initial.npz',
          '--include=fusion_guardmaterial28*_successful_poses.npz','--exclude=*'],remote,folder)
    mat = folder/'换指材料'
    paired = mat/'两指材料与避掌_AB.json'
    if not paired.exists() and (folder.parent/'第二十七轮/fusion_uneven27_B_successful_poses_clearance.json').exists():
        late = mat/'fusion_uneven27_B_handoff12.npz'
        if not late.exists():
            cmd = 'cd '+base+' && source surface19_src/env.sh && python orient28_src/extract.py run/fusion_uneven27_B.json'
            subprocess.run(['ssh','-o','BatchMode=yes','3090',cmd],check=True,timeout=160)
            sync([],remote+late.name,mat)
        subprocess.run([sys.executable,str(mat/'review.py'),'AB'],check=True)
    for p in paths:
        arc = p.with_name(p.stem+'_successful_poses.npz')
        if arc.exists() and not arc.with_name(arc.stem+'_clearance.json').exists():
            analyze(arc)
    if not all(p.with_name(p.stem+'_successful_poses_clearance.json').exists() for p in paths):
        return
    manifest=json.loads((folder.parent/'第二十四轮/避掌三分钟/frozen.json').read_text())
    assert not manifest['smoke']
    assert not set(seeds)&set(manifest['training_seeds']+manifest['held_out_seeds']+[manifest['selection_seed']])
    batches=[]
    for path, seed in zip(paths,seeds,strict=True):
        r=json.loads(path.read_text())
        assert (r['seed'],r['n'],r['steps'])==(seed,128,3000) and r['manifest']==manifest
        assert r['readback_envs']==[128]*3 and r['separated_shapes']==[2,1,1,1,1,1,5]
        with np.load(path.with_name(path.stem+'_initial.npz')) as z:
            for k in ['pose','joints']:
                a=z[k]
                np.testing.assert_array_equal(a,np.broadcast_to(a[0],a.shape))
        gate=json.loads(path.with_name(path.stem+'_gates.json').read_text())
        assert gate['seed']==seed
        scores=[]
        for row,name,model in zip(r['rows'],names,manifest['models'],strict=True):
            assert row['condition']==name and row['finger_mu']==[.65,.5,.5,.35,.5]
            assert row['palm_mu']==.1 and row['cube_mu']==row['shell_mu']==.8
            assert row['checkpoint_sha256']==model['sha256'] and row['finger_lag_ms']==[0,80,60,40,20]
            assert not any(row['invalid']) and row['hold_ticks']==30
            np.testing.assert_array_equal(np.asarray(row['first_drop_tick'])>0,row['drops'])
            gate_row=next(g for g in gate['rows'] if g['condition']==name)
            drop,slow=(np.array(gate_row[k]) for k in ['first_drop_tick','first_slow_end_tick'])
            passed=(drop>3000)&(slow>3000)&(np.array(row['turns'])>=6)&(np.array(row['last10'])>=1)
            np.testing.assert_array_equal(passed,row['passed'])
            scores.append(dict(passed=passed,dropped=drop<=3000,strict12=(slow>600)&(drop>600)))
        batches.append(scores)
    out=dict(seeds=seeds,n_per_condition=256,arms=names,metrics={})
    rng=np.random.default_rng(179521)
    for metric in batches[0][0]:
        arr=[np.stack([r[metric] for r in b]).astype(int) for b in batches]
        pairs=[]
        for a,b in [(1,2),(0,2),(0,1)]:
            delta=[v[b]-v[a] for v in arr]
            draw=sum(rng.choice(v,(12000,len(v))).mean(1) for v in delta)/2
            pairs.append(dict(left=names[a],right=names[b],delta_pp=float(np.mean(delta)*100),
                              ci_pp=(np.quantile(draw,[.025,.975])*100).tolist()))
        out['metrics'][metric]=dict(by_seed=[v.sum(1).tolist() for v in arr],comparisons=pairs)
    out['clearance']=evaluate(paths,names,[(names[1],names[2]),(names[0],names[2])])
    save=folder/'材料过渡避掌两批.json'
    tmp=save.with_suffix('.partial')
    tmp.write_text(json.dumps(out,indent=2,allow_nan=False))
    tmp.replace(save)

if __name__=='__main__':
    while not (folder/'材料过渡避掌两批.json').exists() or not (folder/'换指材料/两指材料与避掌_AB.json').exists():
        try:
            inspect()
        except (subprocess.SubprocessError,EOFError,BadZipFile,json.JSONDecodeError) as exc:
            print(exc,flush=True)
        time.sleep(45)
