"""Compare separated fingertip-pad and shell force signals under identical finger physics."""
import argparse
import itertools
import json
import os
from common import here,np,torch
from cycle_speed_training import WarpedStroke


class PadStudy:
    def __init__(self,args):
        self.args=args
        self.split=os.environ['GMH15_PAD_SEPARATE']=='1'
        sources=['combined','pad','pad_quantized'] if self.split else ['combined']
        self.arms=list(itertools.product(range(2),sources))
        self.names=[f'cycle_{i}_{sense}' for i,sense in self.arms]
        self.video_name=self.names[-1]
        prior=json.loads((here/'run/fusion_cyclespeed12_select.json').read_text())
        self.warp=max(prior['rows'][1:],key=lambda r:r['utility'])['setting']

    def configure(self,sim,layout):
        self.sim=sim
        self.layout=layout
        assert sim.split_pads==self.split and sim.control=='measured7'
        assert abs(sim.control_dt-.02)<1.e-6
        names=sim.pad_body_names
        env=sim.envs[0]
        hand=sim.gym.find_actor_handle(env,'gmh15')
        props=sim.gym.get_actor_rigid_body_properties(env,hand)
        self.mass=sum(p.mass for p in props)
        self.names_by_dof=list(sim.dof_names)
        self.canonical=list(sim.canonical_names)
        self.audit=[]
        device=sim.motor_targets.device
        self.pad_mask=torch.zeros(layout.size,dtype=torch.bool,device=device)
        self.quant_mask=torch.zeros_like(self.pad_mask)
        self.seen=torch.ones_like(self.pad_mask)
        self.total=torch.zeros((layout.size,4),dtype=torch.long,device=device)
        self.pad_mass=[]
        for i in sim.tip_indices+sim.pad_indices:
            assert sim.gym.find_actor_rigid_body_handle(env,hand,names[i])==i
        if self.split:
            self.pad_mass=[props[i].mass for i in sim.pad_indices]
            assert all(v>0 for v in self.pad_mass)
            for (_,sense),ids in zip(self.arms,layout):
                self.pad_mask[ids]=sense!='combined'
                self.quant_mask[ids]=sense=='pad_quantized'

    def controller(self,params,device,weights,layout,entry):
        params[:,7]+=entry[0]
        params[:,8]+=entry[1]
        warp=np.zeros((len(params),2))
        for (i,_),ids in zip(self.arms,layout):
            if i:
                warp[ids]=self.warp
        return WarpedStroke(params,device,weights,warp)

    def sample_touch(self,t,raw):
        sim=self.sim
        if t>0:
            self.seen&=~sim.reset_buf.bool()
        if t%5==0:
            shell=sim.contact_forces[:,sim.tip_indices]
            pad=sim.contact_forces[:,sim.pad_indices] if self.split else torch.zeros_like(shell)
            combined=(shell+pad).norm(dim=2)
            magnitude=pad.norm(dim=2)
            reading=torch.where(self.pad_mask[:,None],magnitude,combined)
            if self.split:
                quat=sim.rigid_states[:,sim.pad_indices,3:7]
                # Rotate the world vector into the URDF pad frame before rounding each component.
                xyz,w=-quat[:,:,:3],quat[:,:,3:4]
                delta=2*torch.cross(xyz,pad,dim=2)
                local=pad+w*delta+torch.cross(xyz,delta,dim=2)
                quantized=(local*10).round().norm(dim=2)/10
                reading=torch.where(self.quant_mask[:,None],quantized,reading)
                if t in (0,100):
                    torch.testing.assert_close(local.norm(dim=2),magnitude,rtol=1.e-4,atol=1.e-4)
            self.held=reading.clamp(0,20).log1p()
            valid=self.seen[:,None]
            self.total[:,0]+=self.seen.long()*5
            self.total[:,1]+=((combined>.25)&valid).sum(1)
            self.total[:,2]+=((magnitude>.25)&valid).sum(1)
            self.total[:,3]+=((combined>.25)&(magnitude<=.25)&valid).sum(1)
            if t in (0,30,65,100,200):
                lane=int(self.layout[0,0])
                self.audit.append(dict(tick=t,joints=sim.dof_states[lane,sim.canonical_indices,0].cpu().tolist(),
                                       palm=sim.rigid_states[lane,sim.pad_body_names.index('right_palm_link'),:7].cpu().tolist(),
                                       tips=sim.rigid_states[lane,sim.tip_indices,:7].cpu().tolist(),
                                       pads=sim.rigid_states[lane,sim.pad_indices,:7].cpu().tolist()))
        if not self.split and t in (0,1,30,99,100):
            torch.testing.assert_close(self.held,raw[:,-1,-5:],rtol=0,atol=1.e-6)
        raw=raw.clone()
        raw[:,-1,-5:]=self.held
        return raw

    def video_forces(self, ids):
        # Store the held 10 Hz magnitude used to compute the action for this frame.
        return self.held[ids].expm1()

    def summarize(self,result):
        for (i,sense),ids,row in zip(self.arms,self.layout,result['rows']):
            row.update(cycle=i,sensor=sense,live_force_samples=self.total[ids].sum(0).cpu().tolist())
        result.update(split=self.split,body_names=self.sim.pad_body_names,hand_mass_kg=self.mass,
                      pad_mass_kg=self.pad_mass,warp=self.warp,canonical_joints=self.canonical,fk_samples=self.audit)


if __name__=='__main__':
    from bus_feedback_trial import run
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--out',required=True)
    args=p.parse_args()
    run(args,experiment=PadStudy(args))
