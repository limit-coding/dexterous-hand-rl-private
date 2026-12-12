"""Verify randomization and summarize the qualifying complete blocks in the lateral pulse experiment."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation

here=Path(__file__).resolve().parent
def review(label,seed):
    base=here/f'fusion_pulse30_{label}'
    r=json.loads(base.with_suffix('.json').read_text())
    g=json.loads(base.with_name(base.name+'_gates.json').read_text())
    assert r['seed']==seed==g['seed'] and r['steps']==3000 and r['n']==384
    assert r['force_step_audit']==[[600,0],[601,4],[602,8],[603,8],[604,8]]
    assert abs(r['actual_duration']-.04)<1e-7 and r['readback_envs']==[384]
    assert r['checkpoint_sha256']=='44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'
    row=r['rows'][0]
    assert row['pad_mu_by_finger']==[.65,.5,.5,.35,.5] and row['finger_lag_ms']==[0,80,60,40,20] and not any(row['invalid'])
    d=r['allocation']
    arm,block,stratum,sign=(np.array(d[k]) for k in ['arm','block','stratum','sign'])
    first_drop,first_slow=(np.array(g['rows'][0][k]) for k in ['first_drop_tick','first_slow_end_tick'])
    np.testing.assert_array_equal(stratum,np.where(first_drop<=600,0,np.where(first_slow<=600,1,2)))
    np.testing.assert_array_equal(d['force_N'],np.array([0.,.15,.30])[arm]*sign)
    rng=np.random.default_rng(np.random.SeedSequence([seed,4287]))
    net,last=(np.array(d[k]) for k in ['net_deg','last_deg'])
    for s in np.unique(stratum):
        group=np.where(stratum==s)[0]
        ii=group[np.lexsort((rng.random(len(group)),net[group]/360+last[group]/120))]
        for j in range(0,len(ii),3):
            lanes=ii[j:j+3]
            np.testing.assert_array_equal(arm[lanes],rng.permutation(3)[:len(lanes)])
    with np.load(base.with_name(base.name+'_trace.npz')) as z:
        pose,ids=z['pose'],z['layout'][0]
        np.testing.assert_array_equal(z['pose_ticks'],np.arange(1,3001))
    turn2=np.zeros(384)
    displacement=(pose[601,ids,0]-pose[599,ids,0])*1000*sign
    for i in np.where(stratum>0)[0]:
        q=Rotation.from_quat(np.vstack([[0,0,0,1],pose[:700,ids[i],3:]]))
        cum=np.r_[0,np.cumsum((q[1:]*q[:-1].inv()).as_rotvec()[:,0])*180/np.pi]
        diff=cum[100:601]-cum[:501]
        np.testing.assert_allclose([net[i],last[i],d['min_deg'][i]],[cum[600],diff[-1],diff.min()],atol=.09)
        turn2[i]=cum[700]-cum[600]
    scores=dict(passed=np.array(row['passed']),dropped=first_drop<=3000,dx_40ms_mm=displacement,next_2s_deg=turn2)
    result=[]
    for b in np.unique(block[(stratum==2)&(block>=0)]):
        lanes=np.where(block==b)[0]
        assert len(lanes)==3 and len(set(sign[lanes]))==1 and np.all(stratum[lanes]==2)
        lanes=lanes[np.argsort(arm[lanes])]
        np.testing.assert_array_equal(arm[lanes],np.arange(3))
        result.append({k:v[lanes].astype(float) for k,v in scores.items()})
    return result,dict(seed=seed,eligible=int((stratum==2).sum()),full_blocks=len(result),
        all_eligible_by_arm=[dict(n=int(((stratum==2)&(arm==a)).sum()),passed=int(scores['passed'][(stratum==2)&(arm==a)].sum())) for a in range(3)])
if __name__=='__main__':
    calibration=json.loads((here/'fusion_pulse30_calibration.json').read_text())
    assert calibration['calls']==8 and calibration['max_speed_error_m_s']<.001
    result=[review(l,s) for l,s in zip('AB',[426139,983217],strict=True)]
    metrics={}
    rng=np.random.default_rng(339471)
    for k in result[0][0][0]:
        samples=[np.stack([v[k] for v in b]) for b,_ in result]
        pool=np.concatenate(samples)
        pairs=[]
        for a,b in [(0,2),(0,1),(1,2)]:
            dx=[v[:,b]-v[:,a] for v in samples]
            draw=sum(rng.choice(v,(12000,len(v))).sum(1) for v in dx)/len(pool)
            pairs.append(dict(left=a,right=b,effect=float(pool[:,b].mean()-pool[:,a].mean()),ci=np.quantile(draw,[.025,.975]).tolist()))
        metrics[k]=dict(means=pool.mean(0).tolist(),comparisons=pairs)
        if k in ['passed','dropped']:
            metrics[k]['counts']=pool.sum(0).astype(int).tolist()
    out=dict(force_N=[0,.15,.30],batch=[x[1] for x in result],calibration_error=calibration['max_speed_error_m_s'],metrics=metrics)
    target=here.parent/'稳定后侧推两批.json'
    target.write_text(json.dumps(out,indent=2,allow_nan=False))
    print(out['batch'],metrics['passed'],metrics['dropped']['counts'])
