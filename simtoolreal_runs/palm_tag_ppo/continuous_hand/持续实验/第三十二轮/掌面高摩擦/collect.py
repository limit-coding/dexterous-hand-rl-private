"""Aggregate paired stability and 3-D stationary windows after auditing raw endpoints."""
import hashlib
import json
from pathlib import Path
import subprocess,sys,time
from zipfile import BadZipFile
import numpy as np

here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(here.parents[2]))
from palm_mesh_review import analyze
from pad_clearance_compare import evaluate
names=['nominal','zero','both080','both120']
pairs=[(0,3),(0,2),(1,3)]
target=root/'高摩擦掌面两批.json'
baseline=root/'正常与零摩擦近乎静止两批.json'
def load(p):return json.loads(p.read_text())
def pool(bs,names,pairs):
    out={}
    rng=np.random.default_rng(981342)
    for k in bs[0]:
        by=[b[k] for b in bs]
        contrasts=[]
        for i,j in pairs:
            delta=[v[j].astype(float)-v[i] for v in by]
            draw=sum(rng.choice(d,(12000,len(d))).mean(1) for d in delta)/len(delta)
            contrasts.append(dict(left=names[i],right=names[j],delta=float(np.mean([d.mean() for d in delta])),ci=np.quantile(draw,[.025,.975]).tolist()))
        out[k]=dict(by_seed=[v.sum(1).tolist() for v in by],contrasts=contrasts)
    return out
def quiet(stem,folder,names,n,seed):
    if not (root/(stem+'_quiet.json')).exists():return
    q=load(root/(stem+'_quiet.json'))
    parent=load(folder/(stem+'.json'))
    assert q['n']==parent['n']==n and q['seed']==parent['seed']==seed and q['names']==names
    assert q['max_center_displacement_mm']==2 and q['max_relative_orientation_deg']==3 and q['observation_Hz']==50
    score={k:np.array([[v[k] for v in arm] for arm in q['trials']],dtype=bool)
           for k in ['early_any','late_any','passed','held']}
    score['dropped']=~score.pop('held')
    for a,r in enumerate(parent['rows']):
        np.testing.assert_array_equal(score['passed'][a],r['passed'])
        np.testing.assert_array_equal(score['dropped'][a],r['drops'])
    return score
def sync():
    inc=['--include=fusion_highmu32'+s for s in ['*.json','*_successful_poses.npz','*_initial.npz','*_modes.npy']]
    subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=12',
        *inc,'--include=fusion_friction31_?_quiet.json','--exclude=*',
        '3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/',str(root)+'/'],timeout=260,check=True)
def save(path,v):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False))
    tmp.replace(path)
def review():
    sync()
    if not baseline.exists():
        old=root.parent/'第三十一轮'
        oldnames=['stock','dual_normal','normal_only','unsupported']
        b=[quiet('fusion_friction31_'+lab,old,oldnames,128,s) for lab,s in zip('AB',[569381,739214])]
        if all(b):
            save(baseline,dict(seeds=[569381,739214],names=oldnames,metrics=pool(b,oldnames,[(1,2),(3,2)])))
    paths=[]
    results=[]
    for lab,s in zip('AB',[483296,947531]):
        stem='fusion_highmu32_'+lab
        q=quiet(stem,root,names,80,s)
        if q is None:return
        path=root/(stem+'.json')
        arc=root/(stem+'_successful_poses.npz')
        if not arc.exists():return
        r=load(path)
        assert r['steps']==3000 and r['readback_envs']==[80]*4
        assert r['checkpoint_sha256']=='44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'
        assert hashlib.sha256((here/'fusion_highmu32_coupon.json').read_bytes()).hexdigest()==r['coupon_hash']
        assert min(load(root/(stem+'_ground.json'))['floor_clearance_lower_bound_mm'])>2
        with np.load(root/(stem+'_initial.npz')) as z:
            for key in ['pose','joints']:
                np.testing.assert_array_equal(z[key],np.broadcast_to(z[key][0],z[key].shape))
            np.testing.assert_array_equal(np.load(root/(stem+'_modes.npy'))[z['layout']],np.broadcast_to(np.arange(4)[:,None],(4,80)))
        gates=load(root/(stem+'_gates.json'))
        assert gates['seed']==s
        for row,gate,cond,pair in zip(r['rows'],gates['rows'],names,[(.1,.8),(0.,0.),(.8,.8),(1.2,1.2)]):
            assert row['condition']==gate['condition']==cond and row['palm_support']
            assert (row['palm_mu'],row['cube_mu_at_palm'])==pair and row['cube_mu_at_fingers']==.8
            assert row['pad_mu_by_finger']==[.65,.5,.5,.35,.5] and not any(row['invalid'])
            strict=(np.array(gate['first_slow_end_tick'])>3000)&(np.array(gate['first_drop_tick'])>3000)&(np.array(row['turns'])>=6)&(np.array(row['last10'])>=1)
            np.testing.assert_array_equal(strict,row['passed'])
        if not arc.with_name(arc.stem+'_clearance.json').exists():analyze(arc)
        paths.append(path)
        results.append(q)
    save(target,dict(names=names,seeds=[483296,947531],primary='both120 minus nominal, strict minute',
        metrics=pool(results,names,pairs),clearance=evaluate(paths,names,[(names[i],names[j]) for i,j in pairs])))
if __name__=='__main__':
    while not target.exists():
        try:review()
        except (subprocess.SubprocessError,EOFError,json.JSONDecodeError,BadZipFile) as exc:print(exc,flush=True)
        if not target.exists():time.sleep(40)
