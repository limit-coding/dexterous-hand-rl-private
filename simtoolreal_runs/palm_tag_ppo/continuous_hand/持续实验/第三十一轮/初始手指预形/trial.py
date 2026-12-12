"""Use a fixed geometric starting hand preshape, then replay the same encoder + pad policy."""
import argparse
import hashlib
import json
from pathlib import Path
from common import np
from guard_fingers import Uneven
from surface_bus import run

frozen=Path(__file__).resolve().with_name('frozen.json')
class Preshape(Uneven):
    def __init__(self,a):
        super().__init__(a)
        d=json.loads(frozen.read_text())
        self.names=d['arms']
        self.video_name='closer'
        self.groups=[(.5,1.)]*3
        self.indices=[self.indices[0]]*3
        self.materials=[(.1,.5,.8)]*3
        self.arms=[(3,'scan')]*3
        a.fixture_xyz_mm=[[-.6,6.6,5.1]]*3
        a.coefficients=[(.1,.65,.5,.5,.35,.5,.8)]*3
        a.start_closures=[x['closure'] for x in d['rows']]
        a.start_joints=[x['joints'] for x in d['rows']]
        self.start_closures=a.start_closures
    def summarize(self,r):
        super().summarize(r)
        r.update(start_closures=self.start_closures,design_sha256=hashlib.sha256(frozen.read_bytes()).hexdigest())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['seed','n','steps']:p.add_argument('--'+k,type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.mode,a.setter,a.radius_mm='validate','spawn',.5
    run(a,experiment=Preshape(a))
