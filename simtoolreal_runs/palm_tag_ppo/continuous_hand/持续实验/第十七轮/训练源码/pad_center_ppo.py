"""Matched PPO fine-tuning with a palm-directed translation cost near the palm."""
import argparse
import itertools
import json
import math
from common import here,np,torch
from pad_ppo_transfer import PadResidual
from palm_gap_training import rotation_columns
from residual_ppo import Rollout,Policy,LIMIT
from sequential_pad_loop import PadLoop


class ClearPPO(PadLoop):
    def __init__(self,args):
        super().__init__(args)
        self.fit=args.mode=='fit'
        self.root=here/'run'
        if self.fit:
            self.candidates=[args.iteration]
        elif args.mode=='select':
            self.candidates=[0,4,8,12]
        else:
            selection=json.loads((self.root/(args.prefix+'_select.json')).read_text())
            assert selection['seed']!=args.seed
            self.candidates=[0,max(selection['ranking'][1:],key=lambda row:row['score'])['iteration']]
        self.settings=[(1,.25,1.5)]*len(self.candidates)
        self.arms=list(itertools.product(range(len(self.candidates)),('sync','scan')))
        self.names=[f'update_{self.candidates[i]}_{timing}' for i,timing in self.arms]
        self.video_name=self.names[-1]
        self.trainer=None
        self.inward=0.

    def configure(self,sim,layout):
        super().configure(sim,layout)
        dev=sim.motor_targets.device
        planes=json.loads((self.root/'palm_fixed_planes12.json').read_text())
        np.testing.assert_allclose(planes['half_size_m'],.027)
        banks=planes['parts']
        assert [r['name'] for r in banks]==['right_palm_link','right_index_camera_link_0']
        normals=torch.tensor(np.concatenate([r['normals'] for r in banks]),dtype=torch.float32,device=dev)
        levels=torch.tensor(np.concatenate([r['support'] for r in banks]),dtype=torch.float32,device=dev)
        counts=[len(r['normals']) for r in banks]
        live=torch.ones(layout.size,dtype=torch.bool,device=dev)
        lower=torch.full((layout.size,),float('inf'),device=dev)
        self.live,self.lower=live,lower
        window=torch.zeros((100,layout.size),device=dev)
        net=torch.zeros_like(lower)
        chunk=torch.zeros_like(lower)
        near_cost=torch.zeros_like(lower)
        previous_xyz=sim.root_states[:,1,:3].clone()
        inward_cost=torch.zeros_like(lower)
        self.inward=inward_cost
        terminal=torch.zeros_like(live)
        touched=torch.zeros_like(live)
        post=sim.post_physics_step
        tick=0

        def measure():
            nonlocal tick
            post()
            root=sim.root_states[:,1]
            matrix=rotation_columns(torch.nn.functional.normalize(root[:,3:7],dim=1))
            radii=.027*torch.matmul(normals,matrix).abs().sum(2)
            a,b=(root[:,:3]@normals.T-levels-radii).split(counts,dim=1)
            gap=torch.minimum(a.amax(1),b.amax(1))
            lower.copy_(torch.minimum(lower,gap))
            if self.fit:
                dx=torch.where(live,sim.extras['rotation_toward_goal'].nan_to_num(),0.)
                net.add_(dx-window[tick%100])
                window[tick%100]=dx
                end=live&(sim.reset_buf.bool()|sim.extras['invalid'].bool()|sim.extras['drop'].bool())
                if tick>=30:
                    palm_gap,face=a.max(1)
                    center_approach=((previous_xyz-root[:,:3])*normals[face]).sum(1)
                    # Distances in m. The old orientation does not enter the
                    # center displacement, so pure rotation incurs zero extra cost.
                    proximity=((.012-palm_gap)/.012).clamp(0,1)
                    cost=60.*center_approach.clamp(0,.002)*proximity*live
                    inward_cost.add_(cost)
                    near_cost.add_(cost)
                    close=gap<=.00101
                    near_cost.add_(.7*(live&close&~touched).float())
                    near_cost.add_(.002*live*((.002-gap)/.002).clamp(0,1))
                    touched.logical_or_(live&close)
                    chunk.add_(dx)
                    terminal.logical_or_(end)
                    if (tick-29)%5==0:
                        reward=4*chunk.clamp(-.35,.35)-1.5*(-chunk).clamp(0,.35)-near_cost
                        if tick>=99:
                            reward-=.55*((math.radians(15)-net)/math.radians(15)).clamp(0,1)
                        reward-=7*terminal.float()
                        self.trainer.rewards.append(reward)
                        self.trainer.done.append(terminal.clone())
                        chunk.zero_()
                        near_cost.zero_()
                        terminal.zero_()
                previous_xyz.copy_(root[:,:3])
                live.logical_and_(~end)
            tick+=1
        sim.post_physics_step=measure

    def checkpoint(self,i):
        return self.root/(f'{self.args.prefix}_iter{i:02d}.pt' if i else 'fusion_residualppo13_iter20.pt')

    def controller(self,params,device,weights,layout,entry):
        params[:,7]+=entry[0]
        params[:,8]+=entry[1]
        models={}
        for i in self.candidates:
            previous=i-1 if self.fit else i
            ckpt=torch.load(self.checkpoint(previous),map_location=device)
            assert ckpt['iteration']==(previous or 20)
            model=Policy().to(device)
            model.load_state_dict(ckpt['model'])
            models[i]=model
            if self.fit:
                # Keep the trained actor and critic; start a fresh optimizer at the sensor change.
                self.trainer=Rollout(model,i,ckpt if previous else None)
                self.trainer.live=self.live
        groups=[(self.candidates[i],timing) for i,timing in self.arms]
        self.ctrl=PadResidual(params,device,weights,models,layout,groups,self.trainer,np.tile(self.warp,(len(params),1)))
        return self.ctrl

    def summarize(self,result):
        super().summarize(result)
        result.update(mode=self.args.mode,ranking=[],parent_checkpoint='fusion_residualppo13_iter20.pt')
        scores={i:[] for i in self.candidates}
        for (j,_),ids,row in zip(self.arms,self.layout,result['rows']):
            gap=self.lower[ids].cpu().numpy()*1000
            assert np.isfinite(gap).all()
            passed=np.array(row['passed'])
            certified=passed&(gap>1.01)
            row.update(iteration=self.candidates[j],certified=certified.tolist(),minimum_plane_mm=gap.tolist(),
                       peak_motor_residual=float(self.ctrl.peak[ids].max()))
            assert 0<row['peak_motor_residual']<=LIMIT+1.e-6
            scores[self.candidates[j]].append(float(certified.mean()+.30*passed.mean()-.35*np.mean(row['drops'])))
        result['ranking']=[dict(iteration=i,score=min(s),by_timing=s) for i,s in scores.items()]
        if self.fit:
            i=self.args.iteration
            assert len(self.trainer.rewards)==(self.args.steps-30)//5
            result['training']=self.trainer.update()
            result['inward_cost_sum']=float(self.inward.sum())
            assert 0.<result['inward_cost_sum']<=.12001*self.args.steps*self.layout.size
            ck=self.checkpoint(i)
            tmp=ck.with_suffix('.tmp')
            torch.save(dict(iteration=i,model=self.trainer.model.state_dict(),optimizer=self.trainer.optimizer.state_dict()),tmp)
            tmp.replace(ck)


if __name__=='__main__':
    from bus_feedback_trial import run
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--mode',choices=['fit','select','validate'],required=True)
    p.add_argument('--prefix',required=True)
    p.add_argument('--iteration',type=int,default=0)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    assert (a.mode=='fit')==(a.iteration>0) and (a.steps-30)%5==0
    run(a,experiment=ClearPPO(a))
