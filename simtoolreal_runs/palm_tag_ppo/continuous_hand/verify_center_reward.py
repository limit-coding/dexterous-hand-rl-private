"""Replay the proposed position cost on held trajectories, including pure rotation controls."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def verify(archive,approaches,planes):
    a=json.loads(approaches.read_text())
    part=json.loads(planes.read_text())['parts'][0]
    assert part['name']=='right_palm_link'
    normals=np.array(part['normals'])
    levels=np.array(part['support'])
    rows=[]
    with np.load(archive) as z:
        pose=z['pose']
        np.testing.assert_array_equal(z['arms'],[r['arm'] for r in a['rows']])
        for j,row in enumerate(a['rows']):
            ends=np.array([e['tick']-1 for e in row['events'] if e['tick']>200],int)
            if not len(ends): continue
            indices=(ends[:,None]+np.arange(-9,1)).reshape(-1)
            p=pose[indices,j]
            prev=pose[indices-1,j]
            R=Rotation.from_quat(p[:,3:]).as_matrix()
            radius=.027*np.abs(normals@R).sum(2)
            gaps=p[:,:3]@normals.T-levels-radius
            face=gaps.argmax(1)
            g=gaps.max(1)
            unit=normals[face]
            weight=np.clip((.012-g)/.012,0,1)
            def cost(prev_xyz,now_xyz):
                return 60*np.clip(((prev_xyz-now_xyz)*unit).sum(1),0,.002)*weight
            forward=cost(prev[:,:3],p[:,:3])
            assert np.all(forward<=.120001)
            assert np.all(cost(p[:,:3],p[:,:3])==0)
            assert np.all(cost(p[:,:3]-unit*.001,p[:,:3])==0)
            np.testing.assert_allclose(cost(p[:,:3]+unit*.001,p[:,:3]),.06*weight,atol=1.e-10)
            by_event=forward.reshape(-1,10).sum(1)
            rows.append(dict(arm=row['arm'],trial=row['trial'],events=len(ends),positive=int((by_event>0).sum()),
                             cumulative_cost=by_event.tolist()))
    return dict(source=archive.name,rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ('archive','approaches','planes','output'):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    r=verify(a.archive,a.approaches,a.planes)
    a.output.write_text(json.dumps(r,indent=2,allow_nan=False))
    print(sum(v['positive'] for v in r['rows']),sum(v['events'] for v in r['rows']))
