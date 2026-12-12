"""Keep encoders live; independently perturb which five tactile samples arrive during the first handoff."""
import argparse
import json
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location
from common import here, np, torch
from surface_bus import run
from sequential_pad_loop import PadLoop

base = Path(__file__).resolve().parent.parent/'highmu32_src/trial.py'
spec = spec_from_file_location('matched_touch_material_test',base)
materials = module_from_spec(spec)
spec.loader.exec_module(materials)
# All four arms in this process have the same dual-shape standard palm.
materials.PAIRS = [(.1,.8)]*4
NAMES = ['own','copy','other','delay']


class Feedback(materials.MaterialTest):
    def __init__(self,a):
        super().__init__(a)
        self.names = NAMES
        self.video_name = 'own'

    def configure(self,sim,layout):
        super().configure(sim,layout)
        n=self.args.n
        assert n%2==0 and layout.shape==(4,n)
        self.pairs=np.random.default_rng(np.random.SeedSequence([self.args.seed,398751])).permutation(n).reshape(-1,2)
        mate=np.empty(n,dtype=int)
        mate[self.pairs[:,0]]=self.pairs[:,1]
        mate[self.pairs[:,1]]=self.pairs[:,0]
        np.testing.assert_array_equal(mate[mate],np.arange(n))
        assert np.all(mate!=np.arange(n))
        device=sim.motor_targets.device
        self.idx=torch.as_tensor(layout,device=device)
        self.donor=torch.as_tensor(layout[0,mate],device=device)
        self.buffer=torch.zeros((11,n,5),device=device)
        self.changed=torch.zeros((4,n),device=device,dtype=torch.int64)
        self.l1=torch.zeros((4,n),device=device)
        self.treatment_frames=0
        self.checked=0
        self.last_tick=-1

    def controller(self,params,device,weights,layout,entry):
        ctrl=super().controller(params,device,weights,layout,entry)
        np.testing.assert_array_equal(ctrl.ids[1].cpu().numpy(),layout.ravel())
        def verify(module, inputs):
            observed=inputs[0][:,14:19]
            expected=self.held[self.idx.flatten()]
            torch.testing.assert_close(observed,expected,rtol=0,atol=1.e-6)
            assert ctrl.t+30==self.last_tick
            self.checked+=1
        ctrl.models[1].actor.register_forward_pre_hook(verify)
        return ctrl

    def sample_touch(self,t,raw):
        out=PadLoop.sample_touch(self,t,raw)
        self.last_tick=t
        own=self.held[self.idx]
        self.buffer[t%11]=own[3]
        if 210<=t<500:
            self.treatment_frames+=1
            acquired=(self.read_ticks[t,self.order][:,None]-self.delays).clamp(min=0)
            # Keep each receiver's actual SDK sample times, including its staggered finger scan.
            for arm,source in ((1,self.idx[1]),(2,self.donor)):
                ids=self.idx[arm]
                read=acquired[ids]
                assert torch.all(t-read<self.depth)
                self.held[ids]=self.history[read%self.depth,source[:,None],self.fingers]
            self.held[self.idx[3]]=self.buffer[(t-10)%11]
            actual=self.held[self.idx]
            torch.testing.assert_close(actual[:2],own[:2],atol=0,rtol=0)
            self.changed+=(actual-own).abs().amax(-1)>1.e-6
            self.l1+=(actual.expm1()-own.expm1()).abs().mean(-1)
            out[:,-1,-5:]=self.held
        torch.testing.assert_close(raw[:,-1,:-5],out[:,-1,:-5],rtol=0,atol=0)
        return out

    def summarize(self,r):
        super().summarize(r)
        changes=self.changed.cpu().numpy()
        assert self.checked==(self.args.steps-30)//5 and self.treatment_frames==290
        assert np.all(changes[:2]==0) and np.all(changes[2:].max(1)>0)
        for row,c,d in zip(r['rows'],changes,self.l1.cpu().numpy()):
            row.update(changed_20ms_frames=c.tolist(),mean_abs_touch_change_N=(d/290).tolist())
        r.update(treatment_ticks=[210,500],extra_delay_ms=200,paired_donors=self.pairs.tolist(),
                 actor_input_checks=self.checked,rewritten_frames=self.treatment_frames)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('seed','n','steps'):p.add_argument('--'+k,type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.mode,a.setter,a.radius_mm,a.domain='validate','spawn',.5,'normal'
    assert all(json.loads((here/'run/fusion_highmu32_coupon.json').read_text())['checks'].values())
    run(a,experiment=Feedback(a))
