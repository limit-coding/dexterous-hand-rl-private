"""Decompose placement, communication phase and repeated-lane variation in a crossed rollout."""
import argparse
import json
from pathlib import Path

import numpy as np


def summarize(report):
    assert [row['condition'] for row in report['rows']]==['replica_a','replica_b']
    phases = np.array(report['clock_phases'])
    offsets = np.array(report['unique_offsets_mm'])
    a,b,r = len(offsets),len(phases),2
    assert (a,b)==(24,12) and report['n']==a*b
    assert np.all(np.abs(offsets)<=report['radius_mm'])
    np.testing.assert_array_equal(report['phase'],np.tile(phases,a))
    result = {}
    for key in ('passed','drops'):
        y = np.stack([v[key] for v in report['rows']],axis=-1).reshape(a,b,r).astype(float)
        cell = y.mean(2)
        pos,clk,avg = cell.mean(1),cell.mean(0),cell.mean()
        ms_pos = b*r*np.sum((pos-avg)**2)/(a-1)
        ms_clk = a*r*np.sum((clk-avg)**2)/(b-1)
        ms_cross = r*np.sum((cell-pos[:,None]-clk[None,:]+avg)**2)/((a-1)*(b-1))
        ms_repeat = np.sum((y-cell[:,:,None])**2)/(a*b*(r-1))
        variances=dict(placement=(ms_pos-ms_cross)/(b*r),clock=(ms_clk-ms_cross)/(a*r),
                       interaction=(ms_cross-ms_repeat)/r,repeat=ms_repeat)
        left,right = y[:,:,0],y[:,:,1]
        same_pos = left[:,:,None]!=right[:,None,:]
        same_clock = left.T[:,:,None]!=right.T[:,None,:]
        result[key]=dict(counts=y.sum((0,1)).astype(int).tolist(),rate=float(avg),
                         disagreement_same_both=float((left!=right).mean()),
                         disagreement_same_pos_different_clock=float(same_pos[:,~np.eye(b,dtype=bool)].mean()),
                         disagreement_same_clock_different_pos=float(same_clock[:,~np.eye(a,dtype=bool)].mean()),
                         position_rates=pos.tolist(),phase_rates=clk.tolist(),signed_variance=variances)
    return dict(seed=report['seed'],radius_mm=report['radius_mm'],positions=a,phases=b,replicates=r,metrics=result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    args=p.parse_args()
    data=summarize(json.loads(args.path.read_text()))
    args.path.with_name(args.path.stem+'_variation.json').write_text(json.dumps(data,indent=2,allow_nan=False))
    print([(k,round(v['rate'],3),v['signed_variance']) for k,v in data['metrics'].items()])
