"""Fine-tune the fused motor residual at the independently selected physical release."""
import argparse
import hashlib
import json
from pathlib import Path
from common import here,np
from pad_clearance_ppo import ClearPPO
from spawn_bus import run


class ReleasePPO(ClearPPO):
    def __init__(self,args):
        super().__init__(args)
        selection_path=here/'run/fusion_spawnfixture18_select.json'
        selection=json.loads(selection_path.read_text())
        design=Path(__file__).with_name('无穿入起点.json')
        assert selection['fixture_sha256']==hashlib.sha256(design.read_bytes()).hexdigest()
        assert selection['seed']!=args.seed and selection['mode']=='select'
        assert selection['checkpoint_sha256']==hashlib.sha256(self.checkpoint(0).read_bytes()).hexdigest()
        chosen=max(selection['ranking'][1:],key=lambda row:row['score'])['placement']
        self.position=json.loads(design.read_text())['rows'][chosen]['shift_mm']
        self.selection_sha=hashlib.sha256(selection_path.read_bytes()).hexdigest()
        args.fixture_xyz_mm=[self.position]*len(self.arms)
        args.setter='spawn'

    def summarize(self,result):
        super().summarize(result)
        result.update(shift_mm=self.position,placement_selection_sha256=self.selection_sha,
                      parent_sha256=hashlib.sha256(self.checkpoint(0).read_bytes()).hexdigest())
        for rank in result['ranking']:
            pairs=[r for r in result['rows'] if r['iteration']==rank['iteration']]
            rank['clearance_score']=rank['score']
            rank['by_timing']=[float(np.mean(r['passed'])-.35*np.mean(r['drops'])) for r in pairs]
            rank['score']=min(rank['by_timing'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--mode',choices=['fit','select','validate'],required=True)
    p.add_argument('--prefix',required=True)
    p.add_argument('--iteration',type=int,default=0)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.radius_mm=.5
    assert (a.mode=='fit')==(a.iteration>0) and (a.steps-30)%5==0
    run(a,experiment=ReleasePPO(a))
