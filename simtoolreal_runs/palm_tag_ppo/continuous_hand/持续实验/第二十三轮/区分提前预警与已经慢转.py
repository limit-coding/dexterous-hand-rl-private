"""Score a frozen warning separately while rotation is still adequate vs already slow."""
from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np

folder=Path(__file__).resolve().parent
prior=folder.parent/'第二十一轮'
sys.path.insert(0,str(prior/'慢窗口预警'))
from fit_warning import dataset, features, risk

def audit(label):
    data=dataset(label)
    weights=prior/'持续旋转预警模型.json'
    model=json.loads(weights.read_text())
    official=json.loads((prior/f'持续旋转预警_{label}.json').read_text())
    assert official['frozen_model_sha256']==hashlib.sha256(weights.read_bytes()).hexdigest()
    with np.load(folder/f'fusion_slow21_{label}_past2.npz') as d:
        all_ticks=d['ticks'][d['take']]
        y0=d['target']
        live0=d['valid']
        assert int(d['seed'])==official['seed'] and str(d['sha256'])==model['sha256']
    indexes=np.searchsorted(all_ticks,data['ticks'])
    np.testing.assert_array_equal(all_ticks[indexes],data['ticks'])
    past=y0[indexes]
    future=data['span_deg']
    alive=data['valid']
    side=np.flatnonzero(data['ticks']+120<=all_ticks[-1])
    forward=np.searchsorted(all_ticks,data['ticks'][side]+120)
    np.testing.assert_array_equal(alive[side],live0[forward])
    np.testing.assert_allclose(future[side][alive[side]],y0[forward][alive[side]],atol=.0002)
    sufficient=past>=15
    clean=np.logical_and.reduce([y0[indexes-i]>=15 for i in range(6)]) # Over the last 1 s, at 0.2 s resolution.
    pos=alive&(future<15)
    onset=pos & ~np.vstack((np.zeros_like(pos[:1]),pos[:-1]))
    # Do not count a left-censored first target already slow at study entry as an incident onset.
    incident=onset.copy()
    incident[0]=False
    flags={}
    for kind in ('phase','encoder','fused'):
        m=model['models'][kind]
        flags[kind]=risk(m,features(data,kind))>=m['threshold']
    flags['past_pose_persistence']=~sufficient
    out={}
    for name,mask in [('all',alive),('past_2s_already_slow',alive&~sufficient),
                      ('past_2s_adequate',alive&sufficient),('past_1s_all_sampled_windows_adequate',alive&clean)]:
        item=dict(windows=int(mask.sum()),slow=int((pos&mask).sum()),incident_onsets=int((incident&mask).sum()),
                  affected_trials=int(np.any(pos&mask,axis=0).sum()))
        for key,flag in flags.items():
            item[key]=dict(detected=int((flag&pos&mask).sum()),false_alerts=int((flag&~pos&mask).sum()),
                           detected_incident_onsets=int((flag&incident&mask).sum()))
        out[name]=item
    assert out['all']['fused']['detected']==official['models']['fused']['detected']
    assert out['all']['fused']['false_alerts']==official['models']['fused']['false_alerts']
    return dict(seed=official['seed'],rows=out)

if __name__=='__main__':
    for label in 'AB':
        output=folder/f'提前预警_{label}.json'
        while not all(p.exists() for p in (folder/f'fusion_slow21_{label}_past2.npz',prior/f'持续旋转预警_{label}.json')):
            time.sleep(30)
        result=audit(label)
        temp=output.with_suffix('.partial')
        temp.write_text(json.dumps(result,indent=2))
        temp.replace(output)
