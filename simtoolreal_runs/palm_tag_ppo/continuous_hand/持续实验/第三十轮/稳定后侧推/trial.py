"""Block-randomized horizontal force pulse after a shared 12-second policy prefix."""
import argparse
import importlib.util
from pathlib import Path
from common import np,torch
from guard_fingers import Uneven
from pulse import PulseGym
from surface_bus import run

source=Path(__file__).resolve().parent.parent/'landmark26_src/trial.py'
spec=importlib.util.spec_from_file_location('landmark_allocation',source)
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class Disturbance(Uneven):
    def __init__(self,a):
        super().__init__(a)
        self.groups=[(.5,1.)]
        self.indices=self.indices[:1]
        self.arms=self.arms[:1]
        self.materials=self.materials[:1]
        self.names=['all']
        self.video_name='all'
        a.fixture_xyz_mm=[[-.6,6.6,5.1]]
        a.coefficients=[(.1,.65,.5,.5,.35,.5,.8)]
    def configure(self,sim,layout):
        super().configure(sim,layout)
        proxy=PulseGym(sim)
        sim.gym=proxy
        self.proxy=proxy
        ids=layout[0]
        dev=sim.motor_targets.device
        angles=torch.zeros((600,len(ids)),device=dev)
        ended=torch.zeros(len(ids),dtype=torch.bool,device=dev)
        parent=sim.post_physics_step
        self.audit=[]
        tick=0
        def record():
            nonlocal tick
            parent()
            tick+=1
            if tick<=600:
                angles[tick-1]=sim.extras['rotation_toward_goal'][ids].nan_to_num()
                ended.logical_or_(sim.reset_buf[ids].bool()|sim.extras['drop'][ids].bool()|sim.extras['invalid'][ids].bool())
            if tick==600:
                cum=np.vstack([np.zeros(len(ids)),np.cumsum(np.rad2deg(angles.cpu().numpy().astype(float)),0)])
                windows=cum[100:]-cum[:-100]
                strata=np.where(ended.cpu().numpy(),0,np.where(windows.min(0)>=15.,2,1))
                arm,block=mod.allocate(self.args.seed,strata,cum[-1],windows[-1])
                rng=np.random.default_rng(np.random.SeedSequence([self.args.seed,324095]))
                units=np.where(block<0,np.arange(len(ids))+len(ids),block)
                signs=rng.choice([-1,1],2*len(ids))[units]
                command=np.asarray([0.,.15,.30])[arm]*signs
                fx=torch.zeros(len(ids),device=dev)
                fx[ids]=torch.as_tensor(command,dtype=fx.dtype,device=dev)
                self.design=dict(arm=arm.tolist(),block=block.tolist(),stratum=strata.tolist(),sign=signs.tolist(),
                    net_deg=cum[-1].tolist(),last_deg=windows[-1].tolist(),min_deg=windows.min(0).tolist(),force_N=command.tolist())
                proxy.arm(fx)
            if 600<=tick<=604:
                self.audit.append([tick,proxy.applied])
        sim.post_physics_step=record
    def summarize(self,r):
        super().summarize(r)
        assert self.audit==[[600,0],[601,4],[602,8],[603,8],[604,8]]
        assert abs(self.proxy.elapsed-.04)<1e-6 and self.proxy.remaining==0
        r.update(allocation=self.design,force_step_audit=self.audit,actual_duration=self.proxy.elapsed,
                 physical_force_site='cube centre of mass, environment X, no torque',onset_tick=600)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['n','seed','steps']:
        p.add_argument('--'+k,type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.mode,a.setter,a.radius_mm='validate','spawn',.5
    run(a,experiment=Disturbance(a))
