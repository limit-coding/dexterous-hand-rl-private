"""Measure required motor target slew in SDK counts on archived successful episodes."""
import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from bare_hand_teleop.hw_map import MOTOR_HI, THUMB_TABLES, NAMES


def calibration():
    urdf=ET.parse(ROOT/'simtoolreal/assets/gmh15/gmh15.urdf')
    grids=[]
    for i in range(7):
        if i<4:
            grids.append([[0.,0.],[1.,10000.]])
            continue
        joint=urdf.find(f".//joint[@name='right_thumb_joint_{i-4}']/limit")
        upper=np.degrees(float(joint.get('upper')))
        a,c=np.asarray(THUMB_TABLES[8+i-4]).T
        end=min(1.,np.interp(MOTOR_HI[i],c,a)/upper)
        x=np.r_[a[(a/upper)<end]/upper,end]
        y=np.minimum(np.interp(x*upper,a,c),MOTOR_HI[i])
        assert (np.diff(x)>0).all() and (np.diff(y)>0).all()
        grids.append(np.column_stack((x,y)).tolist())
    return dict(channels=list(NAMES),tables=grids,software_cps=8000, slow_reference_cps=4500)


def counts(x,cal):
    return np.stack([np.interp(x[...,i],*np.array(t).T) for i,t in enumerate(cal['tables'])],-1)


def audit(path,cal):
    with np.load(path) as z:
        seed=int(z['seed'])
        m=(z['hand'][50:,z['passed'],7:14].astype(float)+1)*.5
        np.testing.assert_array_equal(z['ticks'],np.arange(0,3000,5))
    cps=np.abs(np.diff(counts(m,cal),axis=0))/.1
    result=dict(seed=seed,successes=m.shape[1],intervals_per_episode=len(cps),
                p99_counts_per_s=np.quantile(cps,.99,axis=(0,1)).tolist())
    for rate in (4500,8000):
        over=cps>rate+1
        result[str(rate)]=dict(fraction_each=over.mean((0,1)).tolist(),fraction_any=over.any(2).mean(),
                               median_fraction_per_episode=float(np.median(over.any(2).mean(0))))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    args=p.parse_args()
    cal=calibration()
    out=args.folder/'第十一轮'
    (out/'motor_counts11.json').write_text(json.dumps(cal,indent=2))
    rows=[audit(args.folder/'第八轮'/f'fusion_steady_sensing_{v}8.npz',cal) for v in ('fit','test')]
    (out/'现有动作的电机速度需求.json').write_text(json.dumps(rows,indent=2))
    print([(r['successes'],r['8000']['fraction_any']) for r in rows])
