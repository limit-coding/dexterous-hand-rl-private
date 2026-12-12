import argparse
import json
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
from common import np
from surface_bus import run

base=Path(__file__).resolve().parent.parent/'highmu32_src/trial.py'
spec=spec_from_file_location('same_palm',base)
material=module_from_spec(spec)
spec.loader.exec_module(material)
material.PAIRS=[(.1,.8)]*4
class Trial(material.MaterialTest):
    def __init__(self,a):
        super().__init__(a)
        info=json.loads((Path(__file__).parent/'fixture.json').read_text())
        dx,dy,dz=info['chosen']['offset_mm']
        assert (dx,dy,dz)==(.5,.5,0)
        self.names=['original','x','y','xy']
        self.video_name='xy'
        self.offsets=np.array([[0,0,0],[dx,0,0],[0,dy,0],[dx,dy,0]])
        self.centers=(np.array(info['original_center_mm'])+self.offsets).tolist()
        a.fixture_xyz_mm=self.centers
    def summarize(self,r):
        super().summarize(r)
        r.update(fixture_centers_mm=self.centers,delta_centers_mm=self.offsets.tolist())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('n','steps','seed'):p.add_argument('--'+k,type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.domain,a.mode,a.setter,a.radius_mm='normal','validate','spawn',.5
    run(a,experiment=Trial(a))
