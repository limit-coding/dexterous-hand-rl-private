"""Compare frozen guarded and standard PPO corrections for three uninterrupted minutes."""
import argparse
import hashlib
import json
from pathlib import Path
from common import here,np,torch
from late_training import LateActor
from pad_ppo_transfer import PadResidual
from residual_ppo import Policy
from sequential_pad_loop import PadLoop
from spawn_bus import run

SOURCE=Path(__file__).resolve().parent
NAMES=['reference_scan','continued_scan','guard_scan']


class Frozen(PadLoop):
    def __init__(self,args):
        super().__init__(args)
        manifest=json.loads((SOURCE/args.manifest).read_text())
        assert manifest['smoke']==(args.steps!=9000)
        self.files=manifest['models']
        assert len(self.files)==len(set(m['sha256'] for m in self.files))==3
        self.names=NAMES
        self.settings=[(1,.25,1.5)]*3
        self.arms=[(i,'scan') for i in range(3)]
        self.video_name=self.names[-1]
        selection=json.loads((here/'run/fusion_spawnfixture18_select.json').read_text())
        spec=SOURCE.parent/'spawn18_src/无穿入起点.json'
        assert hashlib.sha256(spec.read_bytes()).hexdigest()==selection['fixture_sha256']
        chosen=max(selection['ranking'][1:],key=lambda r:r['score'])['placement']
        self.shift=json.loads(spec.read_text())['rows'][chosen]['shift_mm']
        assert self.shift==[-.6,6.6,5.1]
        args.fixture_xyz_mm=[self.shift]*3
        self.manifest=manifest

    def controller(self,params,device,weights,layout,entry):
        models=[]
        for idx,m in enumerate(self.files):
            p=(here/'run' if idx==0 else SOURCE/'weights')/m['file']
            assert hashlib.sha256(p.read_bytes()).hexdigest()==m['sha256']
            ck=torch.load(p,map_location=device)
            assert ck['iteration']==m['iteration']
            policy=Policy().to(device).eval()
            policy.load_state_dict(ck['model'])
            models.append(policy)
        assert self.files[0]['sha256']=='44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'
        policies={i:LateActor(models[0],m) for i,m in enumerate(models)}
        params[:,7]+=entry[0]
        params[:,8]+=entry[1]
        self.control=PadResidual(params,device,weights,policies,layout,self.arms,None,np.tile(self.warp,(len(params),1)))
        return self.control

    def summarize(self,result):
        super().summarize(result)
        for row,m,ids in zip(result['rows'],self.files,self.layout):
            peak=self.control.peak[ids].max().item()
            assert 0<peak<=.050001
            row.update(iteration=m['iteration'],checkpoint_sha256=m['sha256'],peak_motor_residual=peak)
        result.update(model_files=self.files,shift_mm=self.shift,manifest=self.manifest)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('seed','n','steps'):
        p.add_argument('--'+k,type=int,required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--manifest',required=True)
    a=p.parse_args()
    a.radius_mm=.5
    a.endurance=a.steps==9000
    a.setter='spawn'
    assert a.steps in (400,9000)
    run(a,experiment=Frozen(a))
