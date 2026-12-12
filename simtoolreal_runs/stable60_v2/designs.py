from pathlib import Path
import itertools,json
base=dict(id=50,gain=1.,anchor=[.02,.24,.55,.78,.98,.52,.99],pull=[0.]*7,low=[0.]*7,high=[1.]*7)
out=[]
for tag,gain,pull,cap in itertools.product([0,25,50],[.7,1.],[0,1.2,3],[0,1]):
    d=dict(base,id=tag,gain=gain)
    d['pull']=[0,pull,pull,pull*.5,0,pull,0]
    if cap:d.update(low=[0,0,.18,.54,.55,.16,.6],high=[.26,.76,.84,.91,1,.9,1])
    out.append(d)
path=Path(__file__).parent
(path/'search.json').write_text(json.dumps(out))
