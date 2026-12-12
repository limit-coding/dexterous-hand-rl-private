"""Check correlated fixture perturbations and compare material effects with clean initial geometry."""
from pathlib import Path
import hashlib,json,sys,subprocess,time
from importlib.util import spec_from_file_location,module_from_spec
from zipfile import BadZipFile
import mujoco as mj
import numpy as np
here=Path(__file__).resolve().parent
out=here.parent
old=out.parent/'第三十二轮'
spec=spec_from_file_location('friction_compare',old/'掌面高摩擦/collect.py')
ref=module_from_spec(spec)
spec.loader.exec_module(ref)
from pad_contact_review import geometry
names=['nominal','zero','both080','both120']
pairs=[(0,3),(0,1),(1,3)]
seeds=[836194,275963]
target=out/'摆放范围与掌面摩擦两批.json'

def initial(stem,seed,radius):
    with np.load(out/(stem+'_initial.npz')) as z:
        pos,joint,offset,layout=(z[k] for k in ['pose','joints','jitter_m','layout'])
        assert int(z['seed'])==seed and joint.shape==(4,128,15)
        np.testing.assert_array_equal(pos,np.broadcast_to(pos[0],pos.shape))
        np.testing.assert_array_equal(joint,np.broadcast_to(joint[0],joint.shape))
        np.testing.assert_allclose(offset,np.random.default_rng(seed).uniform(-radius,radius,(128,3))*.001,atol=1.e-12)
        np.testing.assert_array_equal(np.load(out/(stem+'_modes.npy'))[layout],np.broadcast_to(np.arange(4)[:,None],layout.shape))
    m,d,_,_,adr,cube,qa=geometry()
    geoms=np.flatnonzero((m.geom_type==mj.mjtGeom.mjGEOM_MESH)&(m.geom_contype!=0))
    assert len(geoms)==22
    gaps=[]
    for p,j in zip(pos[0],joint[0]):
        d.qpos[adr]=j
        d.qpos[qa:qa+7]=p[[0,1,2,6,3,4,5]]
        mj.mj_kinematics(m,d)
        gaps.append(min(mj.mj_geomDistance(m,d,int(g),cube,.25,None) for g in geoms)*1000)
    return np.asarray(gaps),offset
def sync():
    subprocess.run(['rsync','-az','-e','ssh -o ConnectTimeout=12 -o BatchMode=yes',
        *['--include=fusion_fixturemu33'+p for p in ['*.json','*_initial.npz','*_successful_poses.npz','*_modes.npy']],
        '--exclude=*','3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/',str(out)+'/'],check=True,timeout=260)
def run():
    sync()
    result=dict(names=names,seeds=seeds,primary='repeat high versus nominal, strict minute with 0.5 mm radius',settings={})
    raw={};offsets={};mask={}
    for setting,radius in [('tight',.5),('wide',1.)]:
        bs=[];paths=[];gaps=[];offsets[setting]=[]
        for lab,seed in zip('AB',seeds):
            stem=f'fusion_fixturemu33_{lab}_{setting}'
            if not all((out/(stem+x)).exists() for x in ['.json','_quiet.json','_successful_poses.npz','_ground.json','_gates.json']):return
            p=out/(stem+'.json');r=ref.load(p);q=ref.load(out/(stem+'_quiet.json'));g=ref.load(out/(stem+'_gates.json'))
            assert r['radius_mm']==radius and r['seed']==q['seed']==g['seed']==seed
            assert r['checkpoint_sha256']=='44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'
            assert r['coupon_hash']==hashlib.sha256((old/'掌面高摩擦/fusion_highmu32_coupon.json').read_bytes()).hexdigest()
            assert min(ref.load(out/(stem+'_ground.json'))['floor_clearance_lower_bound_mm'])>2
            gap,off=initial(stem,seed,radius);gaps.append(gap);offsets[setting].append(off)
            v={k:[] for k in ('passed','dropped','late_quiet','qualified10')}
            for j,(row,gate) in enumerate(zip(r['rows'],g['rows'])):
                assert row['condition']==gate['condition']==q['names'][j]==names[j] and not any(row['invalid'])
                assert row['palm_mu']==[.1,0,.8,1.2][j] and row['cube_mu_at_palm']==[.8,0,.8,1.2][j]
                assert row['pad_mu_by_finger']==[.65,.5,.5,.35,.5] and row['finger_lag_ms']==[0,80,60,40,20]
                drop=np.array(gate['first_drop_tick']);slow=np.array(gate['first_slow_end_tick'])
                ok=(drop>3000)&(slow>3000)&(np.asarray(row['turns'])>=6)&(np.asarray(row['last10'])>=1)
                np.testing.assert_array_equal(ok,row['passed'])
                for k,values in [('passed',ok),('dropped',drop<=3000),('qualified10',np.minimum(drop,slow)>500),
                                 ('late_quiet',[s['late_any'] for s in q['trials'][j]])]:v[k].append(values)
            bs.append({k:np.stack(x) for k,x in v.items()});paths.append(p)
            arc=out/(stem+'_successful_poses.npz')
            if not arc.with_name(arc.stem+'_clearance.json').exists():ref.analyze(arc)
        raw[setting]=bs
        mask[setting]=[gap>=0 for gap in gaps]
        result['settings'][setting]=dict(metrics=ref.pool(bs,names,pairs),initial_clean_by_seed=[int(a.sum()) for a in mask[setting]],
            minimum_initial_mm=[float(g.min()) for g in gaps],clearance=ref.evaluate(paths,names,[(names[i],names[j]) for i,j in pairs]))
    for a,b in zip(offsets['tight'],offsets['wide']):np.testing.assert_allclose(2*a,b,atol=1.e-12)
    clean=[a&b for a,b in zip(mask['tight'],mask['wide'])]
    result['matched_clean_starts_by_seed']=[int(b.sum()) for b in clean]
    for setting in raw:
        valid=[{k:v[:,m] for k,v in b.items()} for b,m in zip(raw[setting],clean)]
        result['settings'][setting]['both_fixture_ranges_clear']=ref.pool(valid,names,pairs)
    rng=np.random.default_rng(382596)
    d=[]
    for a,b in zip(raw['tight'],raw['wide']):
        d.append(np.diff(b['passed'][[0,3]].astype(float),axis=0)[0]-np.diff(a['passed'][[0,3]].astype(float),axis=0)[0])
    draw=sum(rng.choice(x,(12000,len(x))).mean(1) for x in d)/2
    result['wide_minus_tight_high_friction_effect']=dict(delta=float(np.mean(d)),ci=np.quantile(draw,[.025,.975]).tolist())
    ref.save(target,result)
if __name__=='__main__':
    while not target.exists():
        try:run()
        except (subprocess.SubprocessError,EOFError,BadZipFile,json.JSONDecodeError) as exc:print(exc,flush=True)
        if not target.exists():time.sleep(45)
