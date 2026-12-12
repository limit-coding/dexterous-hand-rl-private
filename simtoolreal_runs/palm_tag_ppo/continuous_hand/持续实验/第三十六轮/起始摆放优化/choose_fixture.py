"""Select a fixture offset using prior full-minute trials and a continuous translation clearance bound."""
import hashlib
import itertools
import json
from pathlib import Path
import sys
import mujoco as mj
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

here=Path(__file__).resolve().parent
rounds=here.parents[1]
sys.path.insert(0,str(rounds.parent))
from pad_contact_review import geometry

def design(x):
    return np.column_stack((np.ones(len(x)),x,x*x,x[:,0]*x[:,1],x[:,1]*x[:,2],x[:,0]*x[:,2]))

def load(folder,stem,name):
    path=rounds/folder/(stem+'.json')
    r=json.loads(path.read_text())
    assert r['steps']==3000
    row=next(v for v in r['rows'] if v['condition']==name)
    with np.load(path.with_name(stem+'_initial.npz')) as z:
        offset=z['jitter_m']*1000
        k=[v['condition'] for v in r['rows']].index(name)
        pose=z['pose'][k];joints=z['joints'][k]
        center=pose[:,:3]-offset*.001
        np.testing.assert_allclose(center,np.broadcast_to(center.mean(0),center.shape),atol=3.e-8)
        np.testing.assert_array_equal(joints,np.broadcast_to(joints[0],joints.shape))
        np.testing.assert_array_equal(pose[:,3:],np.tile([0,0,0,1],(len(offset),1)))
        np.testing.assert_allclose(z['offset_xyz_mm'][k],[-.6,6.6,5.1])
    return dict(seed=r['seed'],x=offset,y=np.array(row['passed']),center=center.mean(0),joints=joints[0],file=stem,
                sha=hashlib.sha256(path.read_bytes()).hexdigest())

def fit(batches):
    x=design(np.concatenate([r['x'] for r in batches]))
    y=np.concatenate([r['y'] for r in batches])
    weight=np.concatenate([np.full(len(r['y']),1/len(r['y'])/len(batches)) for r in batches])
    def loss(beta):
        z=x@beta
        ridge=beta.copy();ridge[0]=0
        return weight@(np.logaddexp(0,z)-y*z)+.004*(ridge@ridge)/2,x.T@(weight*(expit(z)-y))+.004*ridge
    opt=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1.e-12})
    assert opt.success,opt.message
    return opt.x

def clearance(center,joints):
    m,d,_,_,adr,cube,qa=geometry()
    geoms=np.flatnonzero((m.geom_type==mj.mjtGeom.mjGEOM_MESH)&(m.geom_contype!=0))
    assert len(geoms)==22
    d.qpos[adr]=joints
    cache={}
    def gap(xyz):
        key=tuple(np.round(xyz,6))
        if key not in cache:
            d.qpos[qa:qa+7]=np.r_[center+xyz*.001,1.,0,0,0]
            mj.mj_kinematics(m,d)
            cache[key]=min(mj.mj_geomDistance(m,d,int(g),cube,.25,None) for g in geoms)*1000
        return cache[key]
    return gap

def main():
    groups=[('第三十一轮','fusion_friction31_{}','dual_normal'),('第三十二轮','fusion_highmu32_{}','nominal'),
            ('第三十三轮','fusion_fixturemu33_{}_wide','nominal')]
    batches=[load(f,s.format(l),arm) for f,s,arm in groups for l in 'AB']
    for r in batches:
        np.testing.assert_allclose(r['center'],batches[0]['center'],atol=3.e-8)
        np.testing.assert_allclose(r['joints'],batches[0]['joints'],atol=1.e-7)
    b=fit(batches)
    gap=clearance(batches[0]['center'],batches[0]['joints'])
    grid=np.array(list(itertools.product(np.linspace(-.5,.5,9),repeat=3)))
    volume=np.array(list(itertools.product(np.linspace(-.5+.5/9,.5-.5/9,9),repeat=3)))
    candidates=[]
    for dx in itertools.product([-.5,0,.5],repeat=3):
        offset=np.asarray(dx)
        lower=min(gap(t) for t in grid+offset)-np.sqrt(3)*.0625
        candidates.append(dict(offset_mm=offset.tolist(),min_clearance_bound_mm=lower,
                               predicted=float(expit(design(volume+offset)@b).mean())))
    allowed=[r for r in candidates if r['min_clearance_bound_mm']>.01]
    base=next(r for r in candidates if r['offset_mm']==[0,0,0])
    best=max(allowed,key=lambda r:r['predicted'])
    # Held-out retrospective check; every prospective trial is still run, including failed starts.
    validations=[load('第三十四轮',f'fusion_handoff34_{l}_normal','reference') for l in 'AB']
    evaluations=[]
    for r in validations:
        p=expit(design(r['x'])@b);idx=np.argsort(p);lo,hi=np.array_split(idx,2)
        evaluations.append(dict(seed=r['seed'],lower_half_pass=int(r['y'][lo].sum()),upper_half_pass=int(r['y'][hi].sum()),half=len(lo)))
    info=dict(baseline=base,chosen=best,original_center_mm=[-.6,6.6,5.1],radius_mm=.5,
              fit_seeds=[r['seed'] for r in batches],fit_n=sum(len(r['y']) for r in batches),
              archives={r['file']:r['sha'] for r in batches},coefficients=b.tolist(),candidates=candidates,held_out=evaluations)
    (here/'摆放冻结记录.json').write_text(json.dumps(info,indent=2,allow_nan=False))
    print(base,best,evaluations)
if __name__=='__main__':main()
