"""Compare geometric clearance at reset while keeping the frozen actor and hand fixed."""
import argparse
import hashlib
import json
from pathlib import Path
from common import np
from fixture_endurance_bus import run
from pad_ppo_transfer import Transfer

class FreeStart(Transfer):
    def __init__(self,args):
        super().__init__(args)
        design=Path(__file__).with_name('无穿入起点.json')
        self.design_digest=hashlib.sha256(design.read_bytes()).hexdigest()
        self.placements=json.loads(design.read_text())['rows']
        if args.mode=='validate':
            from common import here
            record=json.loads((here/'run/fusion_freestart17_select.json').read_text())
            assert record['seed']!=args.seed and record['fixture_sha256']==self.design_digest
            choice=max(record['ranking'][1:],key=lambda v:v['score'])['placement']
            self.indices=[0,choice]
        else:
            self.indices=list(range(len(self.placements)))
        args.fixture_xyz_mm=[self.placements[i]['shift_mm'] for i in self.indices]
        self.arms=[(3,'scan')]*len(self.indices)
        self.names=['nominal' if i==0 else f'free_{i}' for i in self.indices]
        self.video_name=self.names[-1]

    def summarize(self,result):
        super().summarize(result)
        result.update(mode=self.args.mode,ranking=[],fixture_sha256=self.design_digest)
        for row,i in zip(result['rows'],self.indices):
            row['placement']=i
            row['shift_mm']=self.placements[i]['shift_mm']
            score=float(np.mean(row['passed'])-.35*np.mean(row['drops']))
            result['ranking'].append(dict(placement=i,score=score))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=('smoke','select','validate'),required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.endurance=a.steps==9000
    run(a,experiment=FreeStart(a))
