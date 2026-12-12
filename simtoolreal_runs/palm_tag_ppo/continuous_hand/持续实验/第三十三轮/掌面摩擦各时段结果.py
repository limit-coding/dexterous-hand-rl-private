"""Partition first losses and examine which stages account for material differences."""
from pathlib import Path
import json
import numpy as np
from importlib.util import module_from_spec,spec_from_file_location

here=Path(__file__).resolve().parent
old=here.parent/'第三十二轮'
spec=spec_from_file_location('material_stats',old/'掌面高摩擦/collect.py')
stats=module_from_spec(spec);spec.loader.exec_module(stats)
names=['nominal','zero','both080','both120']
rows=[]
for lab in 'AB':
    stem='fusion_highmu32_'+lab
    gates=stats.load(old/(stem+'_gates.json'))
    report=stats.load(old/(stem+'.json'))
    assert report['seed']==gates['seed']
    metrics={}
    for gate,row in zip(gates['rows'],report['rows']):
        drop=np.asarray(gate['first_drop_tick'])
        slow=np.asarray(gate['first_slow_end_tick'])
        first=np.minimum(slow,drop)
        passed=np.asarray(row['passed'])
        assert not np.any(passed&(first<=3000))
        flags={f'qualified_{tick}':first>tick for tick in [100,210,500,600,3000]}
        flags.update(dropped_first=(drop==first)&(drop<slow)&(first<=3000),
            slow_first=(slow==first)&(slow<drop)&(first<=3000),tie_first=(drop==slow)&(first<=3000),
            insufficient_turns_or_tail=(first>3000)&(~passed),passed=passed)
        np.testing.assert_array_equal(sum(flags[k].astype(int) for k in ('dropped_first','slow_first','tie_first','insufficient_turns_or_tail','passed')),np.ones(len(first)))
        for k,v in flags.items():metrics.setdefault(k,[]).append(v)
    rows.append({k:np.stack(v) for k,v in metrics.items()})
result=stats.pool(rows,names,[(0,3),(0,1)])
stats.save(here/'高摩擦首个失分时段.json',dict(names=names,seeds=[483296,947531],metrics=result))
for k,v in result.items():print(k,np.sum(v['by_seed'],axis=0),v['contrasts'][0]['ci'])
