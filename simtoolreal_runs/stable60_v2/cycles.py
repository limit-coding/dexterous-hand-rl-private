import json,math
from pathlib import Path
import numpy as np
rng=np.random.default_rng(61208)
out=[]
for i in range(120):
    strength=float(rng.uniform(3,12))
    amp=float(rng.uniform(.09,.24))
    out.append(dict(id=50,gain=float(rng.uniform(.25,1.15)),anchor=[0,float(rng.uniform(.12,.38)),float(rng.uniform(.5,.62)),float(rng.uniform(.735,.81)),1,float(rng.uniform(.46,.6)),1],
        pull=[0,strength*rng.uniform(.2,.8),strength,strength*.7,0,strength,0],
        low=[0]*7,high=[1]*7,frequency=float(rng.uniform(.8,1.65)),coupling=float(rng.uniform(0,5)),
        amplitude=[0,.04,amp,.025,0,amp*rng.uniform(.8,1.3),0],phase_offset=[0,0,0,-.25,0,-math.pi/2+rng.uniform(-.4,.4),0]))
(Path(__file__).parent/'cycles.json').write_text(json.dumps(out))
