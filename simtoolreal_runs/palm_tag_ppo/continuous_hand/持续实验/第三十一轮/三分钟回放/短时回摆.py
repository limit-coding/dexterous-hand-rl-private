"""Quantify brief reverse and near-still windows hidden by the two-second success gate."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

here=Path(__file__).resolve().parent
old=here.parents[1]/'第二十四轮'
def stats(p,start):
    rot=Rotation.from_quat(np.vstack(([0,0,0,1],p[:,3:7])))
    c=np.r_[0.,np.cumsum(np.rad2deg((rot[1:]*rot[:-1].inv()).as_rotvec()[:,0]))]
    z=c[start:]
    inc=np.diff(z[::5])
    blocks=np.stack([inc>1,np.abs(inc)<=1,inc< -1])
    np.testing.assert_array_equal(blocks.sum(0),np.ones(len(inc)))
    back=np.flatnonzero(np.diff(np.r_[False,blocks[2],False].astype(int))).reshape(-1,2)
    return dict(turns=float(c[-1]/360),forward=float(blocks[0].mean()),near_still=float(blocks[1].mean()),reverse=float(blocks[2].mean()),
        longest_reverse_s=float(max((b-a for a,b in back),default=0)*.1),worst_half_second_deg=float((z[25:]-z[:-25]).min()),
        speed_p10_med_p90_deg_s=np.quantile(inc*10,[.1,.5,.9]).tolist(),reverse_deg=float(-inc[blocks[2]].sum()),
        degrees_per_forward_degree=float(-inc[inc<0].sum()/inc[inc>0].sum()))
def run():
    rows=[]
    for seed in [968243,473512]:
        stem=f'fusion_guardlong24_{seed}'
        report=json.loads((old/(stem+'.json')).read_text())
        g=json.loads((old/(stem+'_successful_poses_clearance.json')).read_text())
        records={v['condition']:v for v in report['rows']}
        with np.load(old/(stem+'_successful_poses.npz')) as z:
            pose=z['pose']
            assert len(pose)==9000 and int(z['seed'])==seed
            np.testing.assert_array_equal(z['arms'],g['arms'])
            np.testing.assert_array_equal(z['trials'],g['trials'])
            for i,(arm,trial,gap) in enumerate(zip(g['arms'],g['trials'],g['minimum_mm'],strict=True)):
                assert records[arm]['passed'][trial]
                v=stats(pose[:,i],600)
                np.testing.assert_allclose(v['turns'],records[arm]['turns'][trial],atol=.002)
                rows.append(dict(seed=seed,arm=arm,trial=trial,clear=gap>1,**v))
    summary={}
    for arm in ['reference_scan','continued_scan','guard_scan']:
        summary[arm]={}
        for tag,subset in [('all',[r for r in rows if r['arm']==arm]),('clear',[r for r in rows if r['arm']==arm and r['clear']])]:
            summary[arm][tag]=dict(n=len(subset),**{key:float(np.median([r[key] for r in subset])) for key in
                ['near_still','reverse','longest_reverse_s','worst_half_second_deg','degrees_per_forward_degree']})
    selected=next(v for v in rows if (v['seed'],v['trial'],v['arm'])==(968243,6,'guard_scan'))
    target=here.parent/'三分钟稳定段短时回摆.json'
    target.write_text(json.dumps(dict(window_seconds=.1,near_still_deg=1,start_s=12,end_s=180,summary=summary,selected=selected,rows=rows),indent=2,allow_nan=False))
    print(summary['reference_scan'],selected)
if __name__=='__main__':run()
