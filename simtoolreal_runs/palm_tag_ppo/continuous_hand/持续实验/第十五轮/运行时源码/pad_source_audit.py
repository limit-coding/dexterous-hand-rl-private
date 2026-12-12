"""At the 10 Hz sensor ticks, check cube and plausible self-contact separately around each pad."""
import argparse
import json
from pathlib import Path
import mujoco as mj
import numpy as np
from pad_contact_review import geometry,FINGERS


def audit(path,geom):
    m,d,pads,shells,adr,cube,qadr=geom
    meta=json.loads(path.with_suffix('.json').read_text())
    with np.load(path) as f:
        forces,joints,pose=[f[name][:,0] for name in ('forces','joints','pose')]
    samples=np.arange(4,len(pose)-1,5)
    mesh=np.flatnonzero(m.geom_type==mj.mjtGeom.mjGEOM_MESH)
    candidates=[]
    for k,s in enumerate(FINGERS):
        parent=m.mesh(f'right_{s}_link_1').id
        # The fixed pad and distal shell are one rigid body in the baseline;
        # the neighboring middle link is excluded by the simulation collision masks.
        candidates.append(np.array([i for i in mesh if i not in (pads[k],shells[k]) and m.geom_dataid[i]!=parent]))
    pad_cube=np.full((len(samples),5),np.inf)
    pad_hand=pad_cube.copy()
    for j,t in enumerate(samples):
        for f in (t-1,t,t+1):
            d.qpos[adr]=joints[f]
            d.qpos[qadr:qadr+7]=pose[f,[0,1,2,6,3,4,5]]
            mj.mj_kinematics(m,d)
            for k,g in enumerate(pads):
                pad_cube[j,k]=min(pad_cube[j,k],mj.mj_geomDistance(m,d,g,cube,.012,None))
                ids=candidates[k]
                # Centered bounding spheres give a conservative rejection for a 6 mm query.
                lower=np.linalg.norm(d.geom_xpos[ids]-d.geom_xpos[g],axis=1)-m.geom_rbound[ids]-m.geom_rbound[g]
                for i in ids[lower<.006]:
                    pad_hand[j,k]=min(pad_hand[j,k],mj.mj_geomDistance(m,d,g,i,.006,None))
    held = meta.get('force_channel') == 'actor_held_five_magnitudes_N'
    if held:
        assert meta['condition'].endswith('pad_quantized') and meta['condition'].startswith('cycle_')
        # Command tick 5 observes world state after step 5 (record 4). The held
        # input for that command is first written to the post-step video at index 5.
        np.testing.assert_array_equal(forces, np.repeat(forces[::5],5,axis=0)[:len(forces)])
    force=forces[samples+int(held)]
    rows=[]
    for threshold in (.25,1.):
        for k,name in enumerate((*FINGERS,'all')):
            f=force if k==5 else force[:,k]
            c=pad_cube if k==5 else pad_cube[:,k]
            h=pad_hand if k==5 else pad_hand[:,k]
            active=f>threshold
            near_cube=active&(c<=.002)
            near_hand=active&~near_cube&(h<=.002)
            neither=active&~near_cube&~near_hand
            assert np.all(near_cube.astype(int)+near_hand+neither==active)
            rows.append(dict(finger=name,threshold_N=threshold,active=int(active.sum()),
                             near_cube=int(near_cube.sum()),near_hand_only=int(near_hand.sum()),
                             both_gaps_gt2mm=int(neither.sum()),both_gaps_gt5mm=int((active&(c>.005)&(h>.005)).sum())))
    return dict(seed=meta['seed'],condition=meta['condition'],trial=meta['original_trial'],recorded_10hz_ticks=len(samples),rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('files',nargs='+',type=Path)
    a=p.parse_args()
    geom=geometry()
    results=[audit(f,geom) for f in a.files]
    a.out.write_text(json.dumps(results,indent=2))
    for r in results:
        print(r['seed'],[v for v in r['rows'] if v['finger']=='all'])
