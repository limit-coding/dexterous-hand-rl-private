"""Preserve the first 4.2 s and fine-tune the ensuing handoffs on the measured bus."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from common import here, np, torch
from pad_clearance_ppo import ClearPPO
from pad_ppo_transfer import PadResidual
from residual_ppo import Policy, Rollout
from sequential_pad_loop import PadLoop
from spawn_bus import run

SOURCE = Path(__file__).resolve().parent
WARM = SOURCE.parent/'slow21_src/fusion_spawnppo18_iter12.pt'
LOCKED = (210-30)//5


def mix_weight(decision):
    return min(1., max(0., (decision-LOCKED+1)/5))


class LateRollout(Rollout):
    def __init__(self, model, warm, iteration, previous):
        super().__init__(model, iteration, previous)
        self.warm = warm
        self.decisions = 0

    def act(self, x, live):
        alpha = mix_weight(self.decisions)
        self.decisions += 1
        if alpha == 0:
            return self.warm.actor(x).tanh()
        sampled = super().act(x, live)
        if alpha < 1:
            return torch.lerp(self.warm.actor(x).tanh(), sampled, alpha)
        return sampled

    def update(self):
        assert self.decisions == len(self.rewards)
        assert len(self.records) == self.decisions-LOCKED
        self.rewards = self.rewards[LOCKED:]
        self.done = self.done[LOCKED:]
        return super().update()


class LateActor:
    def __init__(self, warm, policy):
        self.warm, self.policy = warm, policy
        self.decisions = 0

    def actor(self, x):
        alpha = mix_weight(self.decisions)
        self.decisions += 1
        if alpha == 0 or self.policy is self.warm:
            return self.warm.actor(x)
        logits = self.policy.actor(x)
        if alpha == 1:
            return logits
        act = torch.lerp(self.warm.actor(x).tanh(), logits.tanh(), alpha)
        return act.clamp(-.9999999,.9999999).atanh()


def candidate(root, prefix, seed):
    record = json.loads((root/(prefix+'_select.json')).read_text())
    assert record['seed'] != seed
    return max(record['ranking'][1:], key=lambda x: x['score'])['iteration']


class LatePPO(ClearPPO):
    def __init__(self, args):
        PadLoop.__init__(self, args)
        self.root = here/'run'
        self.fit = args.mode == 'fit'
        self.trainer = None
        position = json.loads((self.root/'fusion_spawnfixture18_select.json').read_text())
        assert position['seed'] != args.seed
        chosen = max(position['ranking'][1:],key=lambda r:r['score'])['placement']
        geometry = json.loads((SOURCE.parent/'spawn18_src/无穿入起点.json').read_text())
        self.shift = geometry['rows'][chosen]['shift_mm']
        assert self.shift == [-.6,6.6,5.1]
        if self.fit:
            self.candidates = [args.iteration]
        elif args.mode == 'select':
            self.candidates = [0,4,8]
        else:
            self.candidates = [0,1,2]
        self.arms = [(i,'scan') for i in range(len(self.candidates))]
        self.names = ['update_%d_scan' % i for i in self.candidates]
        self.settings = [(1,.25,1.5)] * len(self.arms)
        self.models_to_test = [WARM]
        if args.mode == 'validate':
            self.names = ['warm_scan','continued_scan','window_scan']
            for variant in ('continued','window'):
                prefix = 'fusion_late21_'+variant
                it = candidate(self.root,prefix,args.seed)
                self.models_to_test.append(self.root/(prefix+'_iter%02d.pt' % it))
        self.video_name = self.names[-1]
        args.fixture_xyz_mm = [self.shift] * len(self.arms)
        args.setter='spawn'

    def checkpoint(self, iteration):
        if iteration == 0:
            return WARM
        return self.root/(self.args.prefix+'_iter%02d.pt' % iteration)

    def controller(self, params, device, weights, layout, entry):
        def load(path):
            saved = torch.load(path,map_location=device)
            model = Policy().to(device).eval()
            model.load_state_dict(saved['model'])
            return model, saved

        warm, ck = load(WARM)
        assert ck['iteration'] == 12
        params[:,7] += entry[0]
        params[:,8] += entry[1]
        policies = {}
        self.used = []
        for j,i in enumerate(self.candidates):
            path = (self.models_to_test[j] if self.args.mode=='validate' else
                    self.checkpoint(i-1 if self.fit else i))
            policy, saved = load(path)
            if path == WARM and not self.fit:
                policy = warm
            self.used.append(dict(file=path.name,iteration=saved['iteration'],
                                  sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            policies[i] = LateActor(warm,policy)
            if self.fit:
                self.trainer = LateRollout(policy,warm,i,saved if i>1 else None)
                self.trainer.live = self.live
        groups = [(self.candidates[i], mode) for i,mode in self.arms]
        self.ctrl = PadResidual(params, device, weights, policies,layout,groups,self.trainer,
                                np.tile(self.warp,(len(params),1)))
        return self.ctrl

    def configure(self, sim, layout):
        super().configure(sim,layout)
        previous = sim.post_physics_step
        device = sim.motor_targets.device
        live = torch.ones(layout.size,dtype=torch.bool,device=device)
        self.end = torch.full_like(live,-1,dtype=torch.long)
        self.drop = self.end.clone()
        circular = torch.zeros((100,layout.size),device=device)
        total = torch.zeros(layout.size,device=device)
        worst = torch.zeros_like(total)
        pending = torch.zeros_like(total)
        self.cost = torch.zeros_like(total)
        tick = 0

        def measure():
            nonlocal tick
            previous()
            tick += 1
            drop = sim.extras['drop'].bool()
            ended = sim.reset_buf.bool() | drop | sim.extras['invalid'].bool()
            self.end[live & ended] = tick
            self.drop[live & drop] = tick
            live.logical_and_(~ended)
            dx = torch.where(live,sim.extras['rotation_toward_goal'].nan_to_num(),0.)
            slot = (tick-1)%100
            total.add_(dx-circular[slot])
            circular[slot] = dx
            if tick >= 310:
                # Worst two-second window beginning at or after 4.2 s. A 22.5 degree
                # margin leaves room above the 15 degree acceptance threshold.
                severity = ((math.radians(22.5)-total)/math.radians(37.5)).clamp(0,1)
                increment = torch.where(live, (severity-worst).clamp_min(0),0.)
                worst.add_(increment)
                pending.add_(4*increment)
            if tick >= 35 and tick%5==0:
                if self.fit and self.args.variant == 'window':
                    self.trainer.rewards[-1].sub_(pending)
                    self.cost.add_(pending)
                pending.zero_()

        sim.post_physics_step = measure

    def summarize(self, result):
        super().summarize(result)
        for row, ids in zip(result['rows'], self.layout):
            ticks = self.drop[ids].cpu().numpy()
            np.testing.assert_array_equal(ticks>0,row['drops'])
            row.update(first_drop_tick=ticks.tolist())
        for rank, row in zip(result['ranking'], result['rows']):
            rank['score'] = float(np.mean(row['passed'])-.35*np.mean(row['drops']))
        if self.args.mode == 'validate':
            for row, model in zip(result['rows'], self.used):
                row.update(iteration=model['iteration'], checkpoint_sha256=model['sha256'])
            for rank, model in zip(result['ranking'], self.used):
                rank['iteration'] = model['iteration']
        assert float(self.cost.max()) < 4.00001
        if self.fit and self.args.variant == 'window':
            assert float(self.cost.max()) > 0
        result.update(model_files=self.used, shift_mm=self.shift, variant=self.args.variant,
                      first_modifiable_tick=210, full_weight_tick=230,
                      extra_cost_mean=float(self.cost.mean()), extra_cost_max=float(self.cost.max()),
                      parent_checkpoint=WARM.name, warm_sha256=hashlib.sha256(WARM.read_bytes()).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--variant',choices=['continued','window','compare'],required=True)
    p.add_argument('--mode',choices=['fit','select','validate'],required=True)
    p.add_argument('--prefix',required=True)
    p.add_argument('--iteration',type=int,default=0)
    p.add_argument('--out',required=True)
    a=p.parse_args();a.radius_mm=.5
    assert (a.mode=='fit')==(a.iteration>0) and a.steps>=350 and a.steps%5==0
    assert (a.variant=='compare')==(a.mode=='validate')
    run(a,experiment=LatePPO(a))
