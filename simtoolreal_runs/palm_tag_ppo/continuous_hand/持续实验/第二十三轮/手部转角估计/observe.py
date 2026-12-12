"""Record the unchanged fusion actor's inputs across three fingertip materials."""
import argparse
import hashlib
from pathlib import Path

from common import here, np, torch
from finger_trial import FingerTrial
from pad_ppo_transfer import PadResidual
from residual_ppo import Policy
from surface_bus import run
from vector_stream import VectorStream


class Observe(VectorStream,FingerTrial):
    def __init__(self,args):
        super().__init__(args)
        self.materials = [(.1,mu,.8) for mu in (.8,.5,.3)]
        self.indices = [self.indices[0]] * 3
        self.arms = [(3,'scan')] * 3
        self.names = ['pad8_tuned','pad5_tuned','pad3_tuned']
        self.video_name = self.names[1]
        args.fixture_xyz_mm = [self.placements[i]['shift_mm'] for i in self.indices]
        args.coefficients = self.materials
        self.frames, self.ticks = [], []

    def configure(self,sim,layout):
        super().configure(sim,layout)
        self.end = torch.full_like(self.first_drop,-1)
        self.test_pose = []
        parent = sim.post_physics_step
        tick = 0

        def record():
            nonlocal tick
            parent()
            tick += 1
            stopped = sim.reset_buf.bool() | sim.extras['drop'].bool() | sim.extras['invalid'].bool()
            self.end[(self.end<0) & stopped] = tick
            if self.args.steps<3000:
                self.test_pose.append(sim.root_states[:,1,:7].cpu().numpy().copy())

        sim.post_physics_step = record

    def controller(self,params,device,weights,layout,entry):
        path = here/'run/fusion_spawnppo18_iter12.pt'
        self.digest = hashlib.sha256(path.read_bytes()).hexdigest()
        saved = torch.load(path,map_location=device)
        self.iteration = saved['iteration']
        assert self.iteration == 12
        model = Policy().to(device).eval()
        model.load_state_dict(saved['model'])
        params[:,7] += entry[0]
        params[:,8] += entry[1]
        self.control = PadResidual(params,device,weights,{1:model},layout,[(1,'scan')]*3,None,
                                   np.tile(self.warp,(len(params),1)))
        np.testing.assert_array_equal(self.control.ids[1].cpu().numpy(),layout.ravel())

        def observe(module, inputs):
            self.ticks.append(self.control.t+30)
            self.frames.append(inputs[0].detach().cpu().numpy().copy())

        model.actor.register_forward_pre_hook(observe)
        return self.control

    def summarize(self,result):
        super().summarize(result)
        root = here/'run'
        steps,n = self.args.steps,self.args.n
        np.testing.assert_array_equal(self.ticks,np.arange(30,steps,5))
        x = np.stack(self.frames)
        assert x.shape == (len(self.ticks),3*n,37)
        end = self.end[self.layout.ravel()].cpu().numpy()
        for j,r in enumerate(result['rows']):
            stopped = end[j*n:(j+1)*n]>=0
            np.testing.assert_array_equal(stopped,np.asarray(r['drops'])|np.asarray(r.get('invalid',[False]*n)))
        np.savez_compressed(root/(self.args.out+'_decisions.npz'),x=x,ticks=self.ticks,first_end=end,
                            layout=self.layout,sha256=self.digest,seed=self.args.seed)
        self.save_vectors(result)
        if self.test_pose:
            np.savez_compressed(root/(self.args.out+'_trace.npz'),pose=self.test_pose,layout=self.layout,
                                pose_ticks=np.arange(1,steps+1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('seed','n','steps'):
        p.add_argument('--'+key,type=int,required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--no-vector',action='store_true')
    a=p.parse_args()
    a.mode='validate'
    a.radius_mm=.5
    a.setter='spawn'
    run(a,experiment=Observe(a))
