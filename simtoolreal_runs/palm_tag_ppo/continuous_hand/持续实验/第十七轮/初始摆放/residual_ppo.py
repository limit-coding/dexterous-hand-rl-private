"""Bounded motor residual and clipped PPO on finite, independent simulated episodes."""
import torch
from torch import nn
from torch.distributions import Normal

MOTORS = [2, 4, 5]
LIMIT = .05
NOISE = .48
FEATURES = 37


def features(history, phase, tick, last):
    latest, previous = history[:, -1], history[:, 1]
    enc = latest[:, :7]
    touch = latest[:, -5:]
    angle = 2*torch.pi*phase.remainder(1.)
    return torch.cat((latest[:, :14], touch, enc-previous[:, :7],
                      touch-previous[:, -5:], angle.sin()[:,None], angle.cos()[:,None],
                      torch.full_like(angle[:,None], min(1., tick*.02/4)), last),dim=1)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(FEATURES,96),nn.Tanh(),nn.Linear(96,64),nn.Tanh(),nn.Linear(64,3))
        self.critic = nn.Sequential(nn.Linear(FEATURES,96),nn.Tanh(),nn.Linear(96,64),nn.Tanh(),nn.Linear(64,1))
        # The deterministic untrained action is exactly the frozen baseline.
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)


class Rollout:
    def __init__(self,model,iteration,previous):
        self.model = model
        self.optimizer = torch.optim.Adam([
            {'params':model.actor.parameters(),'lr':.00035},
            {'params':model.critic.parameters(),'lr':.0008}])
        if previous is not None:
            self.optimizer.load_state_dict(previous['optimizer'])
        self.iteration = iteration
        self.records = []
        self.rewards = []
        self.done = []

    def act(self,x,live):
        mean = self.model.actor(x)
        dist = Normal(mean,NOISE)
        action = dist.sample()
        self.records.append((x.detach(),action,dist.log_prob(action).sum(-1),
                             self.model.critic(x).flatten(),live.clone()))
        return action.tanh()

    @torch.enable_grad()
    def update(self):
        assert len(self.records)==len(self.rewards)==len(self.done)
        x,a,logp,value,valid = [torch.stack(v) for v in zip(*self.records)]
        r,done = torch.stack(self.rewards),torch.stack(self.done)
        assert torch.all(~valid[1:] | valid[:-1])
        assert torch.equal(valid[1:],(valid&~done)[:-1])
        # Each batch is a finite episode, with zero bootstrap at its final boundary.
        gae = torch.zeros_like(value[-1])
        next_value = torch.zeros_like(gae)
        advantage = torch.empty_like(value)
        for t in reversed(range(len(r))):
            continues = (~done[t]).float()
            gae = r[t]+.985*continues*next_value-value[t]+.985*.95*continues*gae
            advantage[t] = gae
            next_value = value[t]
        target = (advantage+value)[valid]
        advantage = advantage[valid]
        advantage = (advantage-advantage.mean())/(advantage.std(unbiased=False)+1.e-6)
        x,a,logp = x[valid],a[valid],logp[valid]
        losses,kl = [],[]
        for _ in range(3):
            for batch in torch.randperm(len(a),device=a.device).split(1024):
                dist = Normal(self.model.actor(x[batch]),NOISE)
                ratio = (dist.log_prob(a[batch]).sum(1)-logp[batch]).exp()
                weight = advantage[batch]
                ploss = -torch.minimum(ratio*weight,ratio.clamp(.82,1.18)*weight).mean()
                vloss = (self.model.critic(x[batch]).flatten()-target[batch]).square().mean()
                loss = ploss+.5*vloss
                assert torch.isfinite(loss).item()
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(),1.)
                self.optimizer.step()
                losses.append(float(vloss.detach()))
                kl.append(float((ratio-1.-ratio.log()).detach().mean()))
        with torch.no_grad():
            change = (self.model.actor(x).tanh().abs().mean()*LIMIT).item()
        return dict(valid_decisions=int(len(a)),decision_steps=len(r),
                    reward_per_live_decision=float(r[valid].mean()),mean_value_loss=sum(losses)/len(losses),
                    approx_kl=sum(kl)/len(kl),mean_absolute_policy_offset=float(change))
