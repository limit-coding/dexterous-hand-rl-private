"""Fine-tune the same fused policy on constant or varied pad friction with matched compute."""
import argparse
import hashlib
import json
from pathlib import Path

from common import here, np, torch
from finger_groups import shape_groups
from pad_clearance_ppo import ClearPPO
from pad_ppo_transfer import PadResidual
from residual_ppo import Policy, Rollout
from sequential_pad_loop import PadLoop
from surface_bus import run

SOURCE = Path(__file__).resolve().parent
WARM = here / 'run/fusion_spawnppo18_iter12.pt'


def chosen(folder, prefix, test_seed):
    selection = json.loads((folder/(prefix+'_select.json')).read_text())
    assert selection['seed'] != test_seed
    return max(selection['ranking'][1:],key=lambda item:item['score'])['iteration']


class PadCurriculum(ClearPPO):
    def __init__(self,args):
        PadLoop.__init__(self,args)
        self.root = here/'run'
        self.fit = args.mode == 'fit'
        self.trainer = None
        assert chosen(self.root,'fusion_spawnppo18',args.seed) == 12
        design = SOURCE.parent/'spawn18_src/无穿入起点.json'
        position = json.loads((self.root/'fusion_spawnfixture18_select.json').read_text())
        assert position['fixture_sha256'] == hashlib.sha256(design.read_bytes()).hexdigest()
        i = max(position['ranking'][1:], key=lambda row:row['score'])['placement']
        self.placement = json.loads(design.read_text())['rows'][i]['shift_mm']
        assert self.placement == [-.6,6.6,5.1]
        if self.fit:
            self.candidates = [args.iteration]
            paths = [self.checkpoint(args.iteration-1)]
            levels = ([.8]*3 if args.branch=='constant' else
                      ([.8,.65,.5] if args.iteration<=4 else [.8,.5,.35]))
            names = ['up%d' % args.iteration]
        elif args.mode == 'select':
            self.candidates = [0,4,8]
            paths = [self.checkpoint(i) for i in self.candidates]
            levels = [.8,.5,.35]
            names = ['up%d' % i for i in self.candidates]
        else:
            self.candidates = [0,1,2]
            paths = [WARM]
            names = ['warm','constant','varied']
            for branch in names[1:]:
                prefix = 'fusion_padtrain22_'+branch
                it = chosen(self.root,prefix,args.seed)
                paths.append(self.root/(prefix+'_iter%02d.pt' % it))
            levels = [.8,.5,.3]
        self.source_paths = paths
        self.groups = [(j,slot,mu) for slot,mu in enumerate(levels) for j in range(len(paths))]
        self.arms = [(j,'scan') for j,_,_ in self.groups]
        self.settings = [(1,.25,1.5)] * len(paths)
        self.names = [('%s_slot%d' % (names[j],slot) if self.fit else
                       'pad%d_%s'%(round(100*mu),names[j])) for j,slot,mu in self.groups]
        self.video_name = 'pad50_varied' if args.mode=='validate' else self.names[-1]
        args.fixture_xyz_mm = [self.placement]*len(self.groups)
        args.coefficients = [(.1,mu,.8) for _,_,mu in self.groups]
        args.setter = 'spawn'

    def checkpoint(self, i):
        return self.root/(self.args.prefix+'_iter%02d.pt'%i) if i else WARM

    def configure(self,sim,layout):
        super().configure(sim,layout)
        for coeff,ids in zip(self.args.coefficients,layout):
            for i in ids:
                env=sim.envs[i]
                hand=sim.gym.find_actor_handle(env,'gmh15')
                ranges=sim.gym.get_actor_rigid_body_shape_indices(env,hand)
                groups=shape_groups(sim.pad_body_names,ranges)
                props=sim.gym.get_actor_rigid_shape_properties(env,hand)
                expected=np.full(len(props),.8)
                for group,mu in zip(groups,coeff):
                    expected[list(group)]=mu
                np.testing.assert_allclose([p.friction for p in props],expected,atol=1e-5)
                cube=sim.gym.find_actor_handle(env,'cube')
                assert all(abs(p.friction-.8)<1e-5 for p in sim.gym.get_actor_rigid_shape_properties(env,cube))
        self.shape_counts=[len(g) for g in groups]
        previous=sim.post_physics_step
        live=torch.ones(layout.size,dtype=torch.bool,device=sim.motor_targets.device)
        self.first_drop=torch.full_like(live,-1,dtype=torch.long)
        tick=0

        def measure():
            nonlocal tick
            previous()
            tick+=1
            drop=sim.extras['drop'].bool()
            self.first_drop[live&drop]=tick
            live.logical_and_(~(sim.reset_buf.bool()|sim.extras['invalid'].bool()|drop))

        sim.post_physics_step=measure

    def controller(self,params,device,weights,layout,entry):
        params[:,7]+=entry[0]
        params[:,8]+=entry[1]
        models={}
        self.models_used=[]
        for i,path in zip(self.candidates,self.source_paths):
            ck=torch.load(path,map_location=device)
            assert ck['iteration']==(12 if path==WARM else int(path.stem[-2:]))
            model=Policy().to(device)
            model.load_state_dict(ck['model'])
            models[i]=model
            self.models_used.append(dict(file=path.name,iteration=ck['iteration'],sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            if self.fit:
                self.trainer=Rollout(model,i,ck if i>1 else None)
                self.trainer.live=self.live
        groups=[(self.candidates[j],timing) for j,timing in self.arms]
        self.ctrl=PadResidual(params,device,weights,models,layout,groups,self.trainer,np.tile(self.warp,(len(params),1)))
        return self.ctrl

    def summarize(self,result):
        super().summarize(result)
        for (j,_,mu),row,ids in zip(self.groups,result['rows'],self.layout):
            end=self.first_drop[ids].cpu().numpy()
            np.testing.assert_array_equal(end>0,row['drops'])
            row.update(pad_mu=mu,shell_mu=.8,palm_mu=.1,cube_mu=.8,source=self.models_used[j],first_drop_tick=end.tolist())
        for rank in result['ranking']:
            selected=[r for r in result['rows'] if r['iteration']==rank['iteration']]
            rank['score']=float(np.mean([np.mean(r['passed'])-.35*np.mean(r['drops']) for r in selected]))
        result.update(model_files=self.models_used,branch=self.args.branch,material_write='before_prepare_sim',
                      shape_counts=self.shape_counts,shift_mm=self.placement,parent_checkpoint=WARM.name)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--branch',choices=['constant','varied','compare'],required=True)
    p.add_argument('--mode',choices=['fit','select','validate'],required=True)
    p.add_argument('--prefix',required=True)
    p.add_argument('--iteration',type=int,default=0)
    p.add_argument('--out',required=True)
    a=p.parse_args();a.radius_mm=.5
    assert (a.branch=='compare')==(a.mode=='validate') and (a.iteration>0)==(a.mode=='fit')
    run(a,experiment=PadCurriculum(a))
