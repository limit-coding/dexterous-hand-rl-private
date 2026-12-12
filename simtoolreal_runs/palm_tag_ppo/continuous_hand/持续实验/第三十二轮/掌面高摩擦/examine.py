"""Examine competing drops and signed mesh distance during measured low-motion intervals."""
from pathlib import Path
import sys,json
import numpy as np
import mujoco as mj
here=Path(__file__).resolve().parent
store=here.parent
sys.path.insert(0,str(here.parents[2]))
from palm_mesh_review import fixed_geometry

def examine(family,names,baseline,test):
    m,data,geoms,cube,qa=fixed_geometry()
    records=[]
    common=[]
    for lab in 'AB':
        stem=store/(family+'_'+lab)
        q=json.loads(stem.with_name(stem.name+'_quiet.json').read_text())
        with np.load(str(stem)+'_quiet_poses.npz') as z:
            assert int(z['seed'])==q['seed']
            for arm,trial,tick,poses in zip(z['arms'],z['trials'],z['ticks'],z['pose'],strict=True):
                a=names.index(str(arm))
                rec=q['trials'][a][trial]
                assert rec['late_first_start_s']==tick/50 and len(poses)==101
                gaps=[]
                for pose in poses:
                    data.qpos[qa:qa+7]=pose[[0,1,2,6,3,4,5]]
                    mj.mj_kinematics(m,data)
                    gaps.append(min(mj.mj_geomDistance(m,data,g,cube,.25,None) for g in geoms)*1000)
                records.append(dict(arm=str(arm),trial=int(trial),seed=q['seed'],start=tick/50,min_mm=min(gaps),max_mm=max(gaps),
                    fraction_within_1mm=np.mean(np.array(gaps)<=1)))
        l,r=(q['trials'][names.index(arm)] for arm in (baseline,test))
        paired=np.array([[a['held'] and b['held'],a['late_any'],b['late_any']] for a,b in zip(l,r)])
        selected=paired[paired[:,0],1:]
        common.append(selected)
    rng=np.random.default_rng(267391)
    diff=[s[:,1].astype(int)-s[:,0] for s in common]
    boot_num=0;boot_den=0
    for v in diff:
        boot_num+=rng.choice(v,(12000,len(v))).sum(1)
        boot_den+=len(v)
    return dict(common_held=dict(n=sum(map(len,common)),quiet_counts=np.concatenate(common).sum(0).tolist(),
                    delta=float(np.concatenate(diff).mean()),ci=np.quantile(boot_num/boot_den,[.025,.975]).tolist()),
                intervals={a:dict(n=sum(v['arm']==a for v in records),near_all_frames=sum(v['arm']==a and v['max_mm']<=1 for v in records),
                    clear_all_frames=sum(v['arm']==a and v['min_mm']>1 for v in records)) for a in names},events=records)
if __name__=='__main__':
    result=examine('fusion_friction31',['stock','dual_normal','normal_only','unsupported'],'dual_normal','normal_only')
    (store/'近乎静止时与掌面的间隙.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(result['common_held'],result['intervals'])
