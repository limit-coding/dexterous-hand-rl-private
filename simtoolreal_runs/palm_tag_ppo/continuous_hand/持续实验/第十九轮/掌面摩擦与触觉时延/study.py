"""Cross indicated palm/camera friction with tactile transport delay at a valid release."""
import argparse
import json
from common import here,np,torch
from spawn_fixture import FreeStart
from pad_ppo_transfer import Transfer
from surface_bus import run
from surface_friction import fixed_hand_surfaces

class Study(FreeStart):
    def __init__(self,args):
        super().__init__(args)
        # Delays are applied to all five held pad readings after the existing scan timing.
        self.tests=[(.8,0),(.1,0),(.8,5),(.1,5)]
        self.indices=[self.indices[1]]*len(self.tests)
        assert self.placements[self.indices[0]]['shift_mm']==[-.6,6.6,5.1]
        self.arms=[(3,'scan')]*len(self.tests)
        self.names=[f'palm{int(10*mu)}_delay{lag*20}' for mu,lag in self.tests]
        self.video_name=self.names[0]
        args.fixture_xyz_mm=[self.placements[i]['shift_mm'] for i in self.indices]
        args.palm_mu=[mu for mu,_ in self.tests]
    def configure(self,sim,layout):
        Transfer.configure(self,sim,layout)
        for (mu,_),ids in zip(self.tests,layout):
            for lane in ids:
                env=sim.envs[lane]
                actor,selected=fixed_hand_surfaces(sim,env)
                props=sim.gym.get_actor_rigid_shape_properties(env,actor)
                for i,p in enumerate(props):
                    assert abs(p.friction-(mu if i in selected else .8))<1e-5
                cube=sim.gym.find_actor_handle(env,'cube')
                assert all(abs(p.friction-.8)<1e-5 for p in sim.gym.get_actor_rigid_shape_properties(env,cube))
        dev=sim.root_states.device
        self.lag=torch.empty(layout.size,device=dev,dtype=torch.long)
        for (_,steps),ids in zip(self.tests,layout):
            self.lag[ids]=steps
        self.history_held=torch.empty((6,layout.size,5),device=dev)
        self.source_time=torch.empty_like(self.history_held,dtype=torch.long)
        self.actual_age=torch.zeros_like(self.delays)
        self.changed=torch.zeros(layout.size,dtype=torch.long,device=dev)
    def sample_touch(self,t,raw):
        frame=super().sample_touch(t,raw)
        current=self.held
        prev_index=(t-self.lag).clamp_min(0)%6
        self.history_held[t%6]=current
        read=self.read_ticks[t,self.order][:,None]
        self.source_time[t%6]=(read-self.delays).clamp_min(0)
        delivered=self.history_held[prev_index,self.lanes[:,0]]
        age=t-self.source_time[prev_index,self.lanes[:,0]]
        self.actual_age+=age
        self.changed+=(delivered-current).abs().amax(1)>1.e-7
        frame[:,-1,-5:]=delivered
        self.held=delivered
        if t in (0,30,60,200):
            for (_,steps),ids in zip(self.tests,self.layout):
                lane=int(ids[0]);row=max(0,t-steps)
                k=(self.read_ticks[row,self.order[lane]]-self.delays[lane]).clamp_min(0)
                torch.testing.assert_close(age[lane],t-k)
                torch.testing.assert_close(frame[lane,-1,:21],raw[lane,-1,:21])
        return frame
    def summarize(self,result):
        super().summarize(result)
        for (mu,ticks),ids,row in zip(self.tests,self.layout,result['rows']):
            changed=int(self.changed[ids].sum())
            assert (changed==0 if ticks==0 else changed>0)
            row.update(palm_surface=mu,camera_shell_surface=mu,pad_surface=.8,cube_surface=.8,
                       extra_transport_ms=ticks*20,observations_changed=changed,
                       actual_mean_touch_age_ms=(20*self.actual_age[ids].double().mean(0)/self.args.steps).tolist())
        result['surface_method']='actor_shapes_before_prepare_sim'
        result['coupon']='fusion_surface19_coupon_before_prepare_verified.json'

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True);p.add_argument('--n',type=int,required=True)
    p.add_argument('--steps',type=int,required=True);p.add_argument('--out',required=True)
    a=p.parse_args();a.mode='validate';a.radius_mm=.5;a.setter='spawn'
    assert (here/'run/fusion_surface19_coupon_before_prepare_verified.json').is_file()
    run(a,experiment=Study(a))
