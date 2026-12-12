"""Recompute uninterrupted passing status and verify the exact frozen handoff models."""
import json
import time
import subprocess
from pathlib import Path
from zipfile import BadZipFile
from importlib.util import module_from_spec,spec_from_file_location
import numpy as np

here=Path(__file__).resolve().parent
out=here.parent
spec=spec_from_file_location('audit_handoff',out.parent/'第三十四轮/换指恢复训练/collect.py')
audit=module_from_spec(spec)
spec.loader.exec_module(audit)
audit.out=out
score=audit.score
names=audit.names
frozen=score.load(here/'模型记录.json')
hashes=[audit.warm,frozen['ordinary'],frozen['recovery']]
target=out/'换指优化三分钟两批.json'
prefix='fusion_longhandoff35'

def inspect():
    subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=12',
        *['--include='+prefix+pat for pat in ('*.json','*_initial.npz','*_modes.npy','*_successful_poses.npz')],
        '--exclude=*',audit.remote,str(out)+'/'],check=True,timeout=280)
    samples=[]
    paths=[]
    for lab,seed in zip('AB',(748361,236948)):
        stem=prefix+'_'+lab
        required=['.json','_initial.npz','_modes.npy','_ground.json','_successful_poses.npz','_60s.json','_120s.json','_180s.json']
        if not all((out/(stem+e)).exists() for e in required):return
        r,jitter=audit.audit(stem,64,seed,9000,'normal',names,hashes)
        assert min(score.load(out/(stem+'_ground.json'))['min_bound_mm'])>2
        final=score.load(out/(stem+'_180s.json'))
        assert [a[0] for a in final['arms']]==names
        with np.load(out/(stem+'_initial.npz')) as z:np.testing.assert_array_equal(z['layout'],final['layout'])
        layout=np.array(final['layout'])
        previous=np.ones(layout.size,dtype=bool)
        stats={}
        for minute,rec in enumerate(final['minutes'],1):
            tick=3000*minute
            short=score.load(out/(stem+f'_{60*minute}s.json'))
            assert short['minutes'][-1]==rec and short['seed']==seed
            drop=np.asarray(short['first_drop']);end=np.asarray(short['first_end'])
            assert not np.any(np.asarray(short['first_invalid'])>0)
            done=(end>=0)&(end<=tick)
            dropped=(drop>=0)&(drop<=tick)
            valid=(~done)&(~dropped)&(np.asarray(rec['segment_turns'])>=6)&(np.asarray(rec['last10'])>=1)&(np.asarray(rec['min2'])>=15)
            np.testing.assert_array_equal(valid,rec['passed'])
            previous&=valid
            np.testing.assert_array_equal(previous,rec['cumulative_passed'])
            stats[f'passed_{minute}min']=previous[layout].copy()
            stats[f'dropped_{minute}min']=dropped[layout]
        assert len(final['minutes'])==3
        for i,row in enumerate(r['rows']):
            np.testing.assert_array_equal(row['passed'],stats['passed_3min'][i])
            np.testing.assert_array_equal(row['drops'],stats['dropped_3min'][i])
        arc=out/(stem+'_successful_poses.npz')
        if not arc.with_name(arc.stem+'_clearance.json').exists():score.analyze(arc)
        samples.append(stats)
        paths.append(out/(stem+'.json'))
    score.save(target,dict(names=names,seeds=[748361,236948],hashes=hashes,
        primary='strict uninterrupted 3 minutes on standard palm, recovery training versus ordinary training',
        metrics=score.pool(samples,names,[(1,2),(0,2)]),
        clearance=score.evaluate(paths,names,[('ordinary','recovery'),('reference','recovery')],steps=9000)))
if __name__=='__main__':
    while not target.exists():
        try:inspect()
        except (subprocess.SubprocessError,EOFError,BadZipFile,json.JSONDecodeError) as err:print(err,flush=True)
        if not target.exists():time.sleep(55)
