"""Test an additional cost only where the cube is both near the palm and making little forward progress."""
import argparse
import copy
import hashlib
import json
import math
from common import here,np,torch
from late_training import LatePPO,WARM
from palm_gap_training import rotation_columns
from anatomy import anatomical_groups
from surface_bus import run

class PalmSlow(LatePPO):
    def __init__(self,args):
        template=copy.copy(args)
        template.mode='fit'
        template.iteration=1
        super().__init__(template)
        self.args=args
        self.fit=args.mode=='fit'
        self.candidates=[args.iteration] if self.fit else [0,1,2]
        self.names=[args.branch] if self.fit else ['reference','ordinary','near_slow']
        self.arms=[(i,'scan') for i in range(len(self.candidates))]
        self.settings=[(1,.25,1.5)]*len(self.arms)
        self.video_name=self.names[-1]
        if not self.fit:
            self.models_to_test=[WARM]+[self.root/(args.prefix+'_'+b+'_iter%02d.pt'%args.final_iteration) for b in self.names[1:]]
        args.fixture_xyz_mm=[self.shift]*len(self.arms)
        args.coefficients=[(.1,.65,.5,.5,.35,.5,.8)]*len(self.arms)
        args.setter='spawn'
    def configure(self,sim,layout):
        super().configure(sim,layout)
        self.readback=[]
        high=self.args.domain=='high'
        for ids in layout:
            for i in ids:
                env=sim.envs[i]
                gym=sim.gym
                h,c=[gym.find_actor_handle(env,n) for n in ('gmh15','cube')]
                hp=gym.get_actor_rigid_shape_properties(env,h)
                cp=gym.get_actor_rigid_shape_properties(env,c)
                g=anatomical_groups(sim.pad_body_names,gym.get_actor_rigid_body_shape_indices(env,h))
                expected=np.full(len(hp),.8)
                for idx,value in zip(g,[1.2 if high else .1,.65,.5,.5,.35,.5,.8]):expected[list(idx)]=value
                np.testing.assert_allclose([p.friction for p in hp],expected,atol=1.e-6)
                np.testing.assert_allclose([p.friction for p in cp],[.8,1.2 if high else .8],atol=1.e-6)
                for j,v in enumerate(hp):
                    assert [k for k,p in enumerate(cp) if not p.filter&v.filter]==[int(j in g[0])]
            self.readback.append(len(ids))
        if not self.fit:return
        dev=sim.motor_targets.device
        parts=json.loads((self.root/'palm_fixed_planes12.json').read_text())['parts']
        assert [p['name'] for p in parts]==['right_palm_link','right_index_camera_link_0']
        normals=torch.tensor(np.concatenate([p['normals'] for p in parts]),dtype=torch.float32,device=dev)
        levels=torch.tensor(np.concatenate([p['support'] for p in parts]),dtype=torch.float32,device=dev)
        counts=[len(p['normals']) for p in parts]
        angles=torch.zeros((25,layout.size),device=dev)
        net=torch.zeros(layout.size,device=dev)
        self.exposure=torch.zeros_like(net)
        self.charge=torch.zeros_like(net)
        self.intervals=0
        parent=sim.post_physics_step
        tick=0
        def measure():
            nonlocal tick
            parent()
            tick+=1
            slot=(tick-1)%25
            dx=sim.extras['rotation_toward_goal'].nan_to_num()
            net.add_(dx-angles[slot])
            angles[slot]=dx
            if tick<=210 or tick%5:return
            state=sim.root_states[:,1]
            rotation=rotation_columns(torch.nn.functional.normalize(state[:,3:7],dim=1))
            radius=.027*(normals@rotation).abs().sum(2)
            a,b=(state[:,:3]@normals.T-levels-radius).split(counts,dim=1)
            gap=torch.minimum(a.amax(1),b.amax(1))
            near=((.003-gap)/.003).clamp(0,1)
            slow=(1-net/math.radians(4)).clamp(0,1)
            penalty=.20*near*slow*(self.end<0)
            self.intervals+=1
            self.exposure.add_(penalty)
            if self.args.branch=='near_slow':
                self.trainer.rewards[-1].sub_(penalty)
                self.charge.add_(penalty)
        sim.post_physics_step=measure
    def summarize(self,r):
        super().summarize(r)
        r.update(palm_domain=self.args.domain,finger_mu=[.65,.5,.5,.35,.5],readback_envs=self.readback,
            proximity_m=.003,motion_window_s=.5,forward_threshold_deg=4.,penalty_cap=.20,
            coupon_sha=hashlib.sha256((self.root/'fusion_slowpalm33_coupon.json').read_bytes()).hexdigest())
        if self.fit:
            assert self.intervals==(self.args.steps-210)//5
            np.testing.assert_allclose(self.charge.cpu().numpy(),(self.exposure.cpu().numpy() if self.args.branch=='near_slow' else 0),atol=1.e-7)
            r.update(decisions_after_switch=self.intervals,charge=self.charge.cpu().numpy().tolist(),exposure=self.exposure.cpu().numpy().tolist())
            assert self.charge.max().item()<=.2001*self.intervals
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('seed','n','steps','iteration','final-iteration'):p.add_argument('--'+k,type=int,default=0)
    for k in ('mode','domain','branch','prefix','out'):p.add_argument('--'+k,required=True)
    a=p.parse_args()
    a.variant,a.radius_mm='continued',.5
    assert a.mode in ['fit','validate'] and a.domain in ['normal','high']
    assert a.mode!='fit' or (a.domain=='normal' and a.branch in ['near_slow','ordinary'])
    assert all(json.loads((here/'run/fusion_slowpalm33_coupon.json').read_text())['checks'].values())
    run(a,experiment=PalmSlow(a))
