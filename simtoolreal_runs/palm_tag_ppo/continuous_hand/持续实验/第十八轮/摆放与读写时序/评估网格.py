"""Summarize balanced two-replica crossed experiments, retaining negative estimates."""
import json
from pathlib import Path
import numpy as np

folder=Path(__file__).resolve().parents[1]
def decompose(x):
    placements,clocks,replicas=x.shape
    assert replicas==2 and placements>1 and clocks>1
    cells=x.mean(2)
    by_placement=cells.mean(1)
    by_clock=cells.mean(0)
    mean=cells.mean()
    residual=((x-cells[:,:,None])**2).sum()/(placements*clocks*(replicas-1))
    joint=replicas*((cells-by_placement[:,None]-by_clock[None,:]+mean)**2).sum()/((placements-1)*(clocks-1))
    place_ms=replicas*clocks*((by_placement-mean)**2).sum()/(placements-1)
    clock_ms=replicas*placements*((by_clock-mean)**2).sum()/(clocks-1)
    return dict(rate=float(mean),replica_mismatches=int((x[:,:,0]!=x[:,:,1]).sum()),cells=int(cells.size),
                by_placement=by_placement.tolist(),by_recording_phase=by_clock.tolist(),
                variance_components=dict(position=float((place_ms-joint)/(replicas*clocks)),
                                         recording_phase=float((clock_ms-joint)/(replicas*placements)),
                                         interaction=float((joint-residual)/replicas),replicate=float(residual)))

def audit(path):
    report=json.loads(path.read_text())
    p,c=len(report['position_offsets_mm']),len(report['recording_offsets'])
    rows=report['rows']
    assert len(rows)==2 and report['n']==p*c
    assert len(np.unique(report['recording_offsets']))==c
    np.testing.assert_array_equal(report['phase'],np.tile(report['recording_offsets'],p))
    assert all(row['shift_mm']==[-.6,6.6,5.1] for row in rows)
    return dict(seed=report['seed'],positions=p,phases=c,
                **{k:decompose(np.stack([row[k] for row in rows],axis=-1).reshape(p,c,2)) for k in ['drops','passed']})

if __name__=='__main__':
    # Synthetic tables with a known source of variation exercise the component labels.
    x=np.zeros((4,6,2));x[:2]=1
    v=decompose(x)['variance_components']
    assert v['position']>0 and v['recording_phase']==v['interaction']==v['replicate']==0
    v=decompose(x.transpose(1,0,2))['variance_components']
    assert v['recording_phase']>0 and v['position']==v['interaction']==v['replicate']==0
    paths=[folder/('fusion_spawngrid18_'+s+'.json') for s in 'AB']
    if all(p.exists() for p in paths):
        rows=[audit(p) for p in paths]
        assert [r['seed'] for r in rows]==[491723,739164] and all(r['positions']==24 and r['phases']==12 for r in rows)
        (folder/'摆放时序网格两批.json').write_text(json.dumps(rows,indent=2))
