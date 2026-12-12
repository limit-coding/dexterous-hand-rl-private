"""Test small physical placement changes with a frozen fused policy and fixed goal frame."""
import argparse
import json
from common import here
from fixture_bus import run
from pad_ppo_transfer import Transfer


class Fixture(Transfer):
    def __init__(self,args):
        super().__init__(args)
        offsets=[0.,-3.,-1.5,1.5,3.]
        if args.mode=='validate':
            selection=json.loads((here/'run/fusion_fixture17_select.json').read_text())
            assert selection['mode']=='select' and args.seed!=selection['seed']
            chosen=max(selection['ranking'][1:],key=lambda v:v['score'])
            offsets=[0.,chosen['shift_y_mm']]
        args.fixture_y_mm=offsets
        self.arms=[(3,'scan')]*len(offsets)
        self.names=['nominal']+[f'shift_{i}' for i in range(1,len(offsets))]
        self.video_name=self.names[-1]

    def summarize(self,result):
        super().summarize(result)
        result.update(mode=self.args.mode,ranking=[])
        for row,dx in zip(result['rows'],self.args.fixture_y_mm):
            row['shift_y_mm']=dx
            score=(sum(row['passed'])-.35*sum(row['drops']))/len(row['passed'])
            result['ranking'].append(dict(shift_y_mm=dx,score=score))
        assert len(set(r['shift_y_mm'] for r in result['rows']))==len(result['rows'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=('smoke','select','validate'),required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    run(a,experiment=Fixture(a))
