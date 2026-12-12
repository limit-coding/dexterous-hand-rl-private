"""Per-start clearance before strict failure, with no success-only selection at the early landmarks."""
from pathlib import Path
import json
import sys
import mujoco as mj
import numpy as np

folder = Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[2]))
from palm_mesh_review import fixed_geometry
source = folder.parents[1] / '第二十七轮'
names = ['thumb_low_ring_high','thumb_high_ring_low']

def batch(label, seed):
    stem = f'fusion_uneven27_{label}'
    base = json.loads((source/(stem+'.json')).read_text())
    gates = json.loads((source/(stem+'_gates.json')).read_text())
    final = json.loads((source/(stem+'_successful_poses_clearance.json')).read_text())
    with np.load(folder/(stem+'_handoff12.npz')) as z:
        assert list(z['names'])==names and int(z['seed'])==base['seed']==gates['seed']==final['seed']==seed
        poses = z['pose']
    assert poses.shape==(600,2,128,7)
    model, data, geoms, cube, address = fixed_geometry()
    masks = []
    for arm,name in enumerate(names):
        row = next(r for r in base['rows'] if r['condition']==name)
        assert not any(row['invalid'])
        stage = next(r for r in gates['rows'] if r['condition']==name)
        drop,slow = (np.array(stage[k]) for k in ['first_drop_tick','first_slow_end_tick'])
        near = np.full(128,3001)
        hit = np.zeros((128,2),dtype=bool)
        assert [model.mesh(int(model.geom_dataid[g])).name for g in geoms]==['right_palm_link','right_index_camera_link_0']
        for trial in range(128):
            for tick,p in enumerate(poses[:min(600,drop[trial]),arm,trial],1):
                data.qpos[address:address+7] = p[[0,1,2,6,3,4,5]]
                mj.mj_kinematics(model,data)
                contact = [mj.mj_geomDistance(model,data,g,cube,.25,None)<=.001 for g in geoms]
                if any(contact):
                    hit[trial] = contact
                    near[trial]=tick
                    break
        use = np.asarray(final['arms'])==name
        ids = np.asarray(final['trials'],int)[use]
        ticks = np.asarray(final['first_near_tick'],int)[use]
        passed = np.array(row['passed'])
        np.testing.assert_array_equal(np.sort(ids),np.flatnonzero(passed))
        np.testing.assert_array_equal(near[ids],np.where((ticks>0)&(ticks<=600),ticks,3001))
        fullclear = np.zeros_like(passed)
        fullclear[ids] = np.asarray(final['minimum_mm'])[use]>1.
        results = {}
        for tick in [30,100,210,600]:
            ok = (drop>tick)&(slow>tick)
            results[f'strict_so_far_{tick}'] = ok
            results[f'clear_and_strict_{tick}'] = (near>tick)&ok
            results[f'clear_and_held_{tick}'] = (drop>tick)&(near>tick)
            results[f'dropped_{tick}'] = drop<=tick
            results[f'approached_before_or_at_drop_{tick}'] = near<=tick
        entered = results['clear_and_strict_210']
        first = np.minimum.reduce((near, slow, drop))
        collision_first = entered & (first<=600) & (near==first)
        slow_first = entered & (first<=600) & (slow==first)
        drop_first = entered & (first<=600) & (drop==first)
        ties = collision_first.astype(int)+slow_first.astype(int)+drop_first.astype(int)>1
        unique_near = collision_first & ~ties
        results['next_first_near'] = unique_near
        for key,which in [('palm_only',hit[:,0]&~hit[:,1]),('housing_only',hit[:,1]&~hit[:,0]),('both_parts',hit.all(1))]:
            results['near_first_'+key] = unique_near & which
        for lo,hi in [(210,300),(300,400),(400,500),(500,600)]:
            results[f'near_first_{lo}_{hi}'] = unique_near & (near>lo) & (near<=hi)
        assert np.array_equal(unique_near,results['near_first_palm_only']|results['near_first_housing_only']|results['near_first_both_parts'])
        palm_trials=np.flatnonzero(results['near_first_palm_only'])
        np.savez_compressed(folder/f'首次近掌_{label}_{name}.npz',seed=seed,trials=palm_trials,
                            ticks=near[palm_trials],start=poses[209,arm,palm_trials],
                            end=poses[near[palm_trials]-1,arm,palm_trials])
        results['next_first_slow'] = slow_first & ~ties
        results['next_first_drop'] = drop_first & ~ties
        results['next_first_tie'] = ties
        assert np.array_equal(entered, ties | collision_first | slow_first | drop_first | results['clear_and_strict_600'])
        results.update(passed=passed,strict_clear=fullclear,early_clear_passed=(near>600)&passed)
        masks.append(results)
    return masks

def summarize(labels):
    seeds={'A':428176,'B':795134}
    groups=[batch(lab,seeds[lab]) for lab in labels]
    rng = np.random.default_rng(681539)
    rows = {}
    for metric in groups[0][0]:
        arr=[np.array([r[metric] for r in group],int) for group in groups]
        diff=[a[1]-a[0] for a in arr]
        draw=sum(rng.choice(d,(12000,len(d))).sum(1) for d in diff)/sum(map(len,diff))
        rows[metric]=dict(by_seed=[a.sum(1).tolist() for a in arr],counts=sum(a.sum(1) for a in arr).tolist(),
                          diff_pp=float(np.mean(diff)*100),ci_pp=(100*np.quantile(draw,[.025,.975])).tolist())
    out=folder/('两指材料与避掌_'+labels+'.json')
    out.write_text(json.dumps(dict(seeds=[seeds[lab] for lab in labels],names=names,n_per_seed=128,rows=rows),indent=2))
if __name__=='__main__':
    summarize(sys.argv[1])
