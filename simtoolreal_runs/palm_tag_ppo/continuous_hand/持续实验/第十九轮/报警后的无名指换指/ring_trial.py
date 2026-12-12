"""Randomize an 80 ms delay of the opening ring finger after a frozen hand-only warning."""
import argparse
import hashlib
import json
from common import here,np,torch
from spawn_fixture import FreeStart
from pad_ppo_transfer import Transfer
from ring_bus import run

class RingTrial(FreeStart):
    def __init__(self,args):
        super().__init__(args)
        chosen=self.indices[1]
        self.indices=[chosen]
        self.arms=[(3,'scan')]
        self.names=['fused_ring_trial']
        self.video_name=self.names[0]
        args.fixture_xyz_mm=[self.placements[chosen]['shift_mm']]
        assert args.fixture_xyz_mm==[[-.6,6.6,5.1]]
        path=here/'ring19_src/warning_model.json'
        m=json.loads(path.read_text())
        assert m['seed']!=args.seed
        self.digest_warning=hashlib.sha256(path.read_bytes()).hexdigest()
        self.model=m['models']['40_combined']
        self.threshold=self.model['threshold']
    def configure(self,sim,layout):
        Transfer.configure(self,sim,layout)
        dev=sim.root_states.device
        self.first_drop=torch.full((layout.size,),-1,dtype=torch.long,device=dev)
        self.changed=torch.zeros_like(self.first_drop)
        self.peak=torch.zeros(layout.size,device=dev)
        self.dead=torch.zeros_like(self.first_drop,dtype=torch.bool)
        original=sim.post_physics_step
        tick=0
        def measure():
            nonlocal tick
            original()
            hit=(~self.dead)&sim.extras['drop'].bool()
            self.first_drop[hit]=tick+1
            self.dead|=(sim.reset_buf.bool()|sim.extras['invalid'].bool()|hit)
            tick+=1
        sim.post_physics_step=measure
    def controller(self,params,device,weights,layout,entry):
        ctrl=Transfer.controller(self,params,device,weights,layout,entry)
        mean,scale,w=[torch.as_tensor(self.model[k],device=device,dtype=torch.float32) for k in ('mean','scale','weights')]
        buffer=torch.empty((5,layout.size),device=device)
        original=ctrl.reference
        def reference(history):
            tick=ctrl.t+30
            output=original(history)
            self.nominal=output.clone()
            if tick<=72:
                buffer[tick%5]=output[:,2]
            if tick==40:
                frame=history[:,[0,1,3]]
                enc=(frame[:,:,:7]+1)*.5
                error=(frame[:,:,7:14]-frame[:,:,:7])*.5
                f=torch.cat((enc,error,frame[:,:,-5:]),2)
                feat=torch.cat((f.mean(1),f[:,-1]-f[:,0]),1)
                risk=torch.sigmoid(((feat-mean)/scale).clamp(-5,5)@w[1:]+w[0]).cpu().numpy()
                self.risk=risk
                self.flag=risk>=self.threshold
                self.eligible=(~self.dead).cpu().numpy().copy()
                self.action=np.full(len(risk),-1,int)
                self.block=np.full(len(risk),-1,int)
                rng=np.random.default_rng(np.random.SeedSequence([self.args.seed,8582]))
                pair=0
                for high in (False,True):
                    cohort=np.flatnonzero(self.eligible&(self.flag==high))
                    ranked=cohort[np.argsort(risk[cohort],kind='stable')]
                    for j in range(0,len(ranked)-1,2):
                        group=ranked[j:j+2]
                        self.action[group]=rng.permutation(2)
                        self.block[group]=pair
                        pair+=1
                self.gate=torch.as_tensor((self.action==1)&self.flag,device=device)
            if 40<=tick<=70:
                ramp=min(1.,(tick-39)/4,(71-tick)/5)
                offset=(buffer[(tick-4)%5]-output[:,2]).clamp(0,.04)*ramp*self.gate
                output[:,2]+=offset
                self.peak=torch.maximum(self.peak,offset)
            return output
        ctrl.reference=reference
        return ctrl
    def summarize(self,result):
        super().summarize(result)
        ids=self.layout[0]
        peak=self.peak[ids].cpu().numpy()
        accepted=self.changed[ids].cpu().numpy()
        action,flag=self.action[ids],self.flag[ids]
        assert not peak[(action!=1)|~flag].any() and not accepted[(action!=1)|~flag].any()
        assert peak.max()<=.040001
        dropped=self.first_drop[ids].cpu().numpy()
        np.testing.assert_array_equal(dropped>0,result['rows'][0]['drops'])
        result.update(mode='validate',warning=flag.tolist(),risk=self.risk[ids].tolist(),
                      threshold=self.threshold,settings=['no_change','ring_release_lag80ms_cap0.04'],
                      action=action.tolist(),eligible=self.eligible[ids].tolist(),block=self.block[ids].tolist(),
                      drop_tick=dropped.tolist(),peak_offset=peak.tolist(),accepted_changed_packets=accepted.tolist(),
                      risk_sha256=self.digest_warning,warning_time_s=.80)
        print('treated alerts, changed reference, changed packets',
              int(((action==1)&flag).sum()),int((peak>0).sum()),int((accepted>0).sum()),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True);p.add_argument('--n',type=int,required=True)
    p.add_argument('--steps',type=int,required=True);p.add_argument('--out',required=True)
    a=p.parse_args();a.mode='validate';a.radius_mm=.5;a.setter='spawn'
    run(a,experiment=RingTrial(a))
