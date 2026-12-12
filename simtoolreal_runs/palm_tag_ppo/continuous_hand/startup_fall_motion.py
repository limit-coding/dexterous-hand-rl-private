"""Locate when early-drop trajectories begin departing from the nominal grasp."""
import argparse
import json
from pathlib import Path
import numpy as np

CENTER=np.array([.0038251280957919973,.13162714027292205,.2854683580897926])
CUTS=(60,70,80,85,90,95,100)


def gather(path):
    raw=json.loads(path.read_text())
    with np.load(path.with_name(path.stem+'_trace.npz')) as f:
        np.testing.assert_array_equal(f['pose_ticks'],np.arange(1,3001))
        layout=f['layout']
        p=f['pose'][:220,:,:3].copy()
    records=[]
    for ids,row in zip(layout,raw['rows']):
        coords=p[:,ids]
        escape=(np.linalg.norm(coords-CENTER,axis=2)>.11)|(coords[:,:,2]<.18)
        drop=np.where(escape.any(0),escape.argmax(0)+1,999)
        early=(drop>=100)&(drop<=125)
        passed=np.asarray(row['passed'])
        assert np.all(np.asarray(row['drops'])[early]) and not (early&passed).any()
        arm=dict(name=row['condition'],n=raw['n'],early=int(early.sum()),passed=int(passed.sum()),time=[])
        for t in CUTS:
            # At 2.00 s all selected lanes are still in the hand in these batches.
            eligible=early&(drop>t)
            pos=coords[t-1]
            vel=(pos-coords[t-6])/.1
            shift=np.linalg.norm(pos-CENTER,axis=1)*1000
            vertical=(pos[:,2]-CENTER[2])*1000
            metrics={'center_distance_mm':shift,'vertical_offset_mm':vertical,
                     'speed_mm_s':1000*np.linalg.norm(vel,axis=1),'vertical_speed_mm_s':1000*vel[:,2]}
            arm['time'].append(dict(t=t*.02,early={key:v[eligible].tolist() for key,v in metrics.items()},
                                    successful={key:v[passed].tolist() for key,v in metrics.items()}))
        records.append(arm)
    return dict(seed=raw['seed'],rows=records)


def pool(data):
    summary=[]
    for idx in range(len(data[0]['rows'])):
        groups=[r['rows'][idx] for r in data]
        result=dict(name=groups[0]['name'],early=sum(x['early'] for x in groups),passed=sum(x['passed'] for x in groups),time=[])
        for i,t in enumerate(CUTS):
            entry=dict(t=t*.02)
            for label in ('early','successful'):
                entry[label]={}
                for key in groups[0]['time'][i][label]:
                    x=np.concatenate([g['time'][i][label][key] for g in groups])
                    entry[label][key]=dict(median=float(np.median(x)),q25=float(np.quantile(x,.25)),q75=float(np.quantile(x,.75)),n=len(x))
            result['time'].append(entry)
        summary.append(result)
    return dict(seeds=[r['seed'] for r in data],rows=summary)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('reports',type=Path,nargs='+')
    a=p.parse_args()
    result=pool([gather(path) for path in a.reports])
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False))
    for row in result['rows']:
        print(row['name'],row['early'],[(v['t'],round(v['early']['center_distance_mm']['median'],1),
              round(v['successful']['center_distance_mm']['median'],1)) for v in row['time']])
