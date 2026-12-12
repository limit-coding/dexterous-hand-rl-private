"""Same frozen fused policy and placement tolerance, three fixture centre positions."""
import argparse
import hashlib
import json
from pathlib import Path
from common import np
from guard_fingers import Uneven
from surface_bus import run

frozen=Path(__file__).resolve().with_name('frozen.json')
class FixtureTrial(Uneven):
    def __init__(self,args):
        super().__init__(args)
        self.design=json.loads(frozen.read_text())
        assert args.seed not in self.design['seeds']
        self.names=['original','selected','reverse']
        self.video_name='selected'
        self.groups=[(.5,1.)]*3
        self.indices=[self.indices[0]]*3
        self.arms=[(3,'scan')]*3
        self.materials=[(.1,.5,.8)]*3
        base,delta=(np.array(self.design[k]) for k in ['original','selected_delta_mm'])
        args.fixture_xyz_mm=[(base+s*delta).tolist() for s in [0,1,-1]]
        args.coefficients=[(.1,.65,.5,.5,.35,.5,.8)]*3
    def summarize(self,r):
        super().summarize(r)
        assert self.design['model_sha']==r['checkpoint_sha256']
        r.pop('ranking')
        for row,shift in zip(r['rows'],self.args.fixture_xyz_mm):
            row.pop('placement')
            row['shift_mm']=shift
        r['fixture_design_sha256']=hashlib.sha256(frozen.read_bytes()).hexdigest()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['n','seed','steps']:
        p.add_argument('--'+k,type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.mode,a.setter,a.radius_mm='validate','spawn',.5
    run(a,experiment=FixtureTrial(a))
