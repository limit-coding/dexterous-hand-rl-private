"""Matched-budget on-policy PPO fine-tuning from the same deterministic spin actor."""
from isaacgym import gymapi
import json
import math
from pathlib import Path
import sys
import time
import torch
from torch.distributions import Normal
here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0, str(root))
from nets import Actor, Critic
from physics import EnvCfg, RotEnv

start = time.monotonic()
torch.manual_seed(541203)
n = 256
env = RotEnv(EnvCfg(n,'cuda:0',episode_steps=3000))
out = here/'paired_ppo01'
out.mkdir(exist_ok=False)
ck = torch.load(root/'run/actor-024400.pt',map_location=env.dev)
actor = Actor(env.obs_dim,7,ck['hidden']).to(env.dev)
critic = Critic(env.obs_dim,ck['hidden']).to(env.dev)
actor.load_state_dict(ck['actor'])
saved = torch.load(root/'run/latest.pt',map_location=env.dev)
critic.load_state_dict(saved['modules']['critic'])
opt_a = torch.optim.Adam(actor.parameters(),lr=4e-5)
opt_v = torch.optim.Adam(critic.parameters(),lr=3e-4)
anchor = torch.tensor([.0027,.0705,.2903],device=env.dev)
steps = 0
updates = 0
for mark in range(20,121,20):
    target = 72 + 8*mark
    while steps < target:
        length = min(32,target-steps)
        batch = []
        with torch.no_grad():
            for _ in range(length):
                obs = env.obs()
                dist = Normal(actor(obs),.25)
                raw = dist.sample()
                action = raw.clamp(-1,1)
                tr = env.step(action)
                x, x1 = tr['x0'], tr['x1']
                score, _, _, _ = env.reward_terms(x,x1,action,env.goal)
                error = torch.linalg.vector_norm(x1[...,30:33]-anchor,dim=-1)
                accel = (x1[...,15:30]-x[...,15:30])/.02
                reward = score-180*error-.08*torch.log1p((accel/50).square()).mean(-1)-5*tr['drop'].float()
                batch.append((obs,raw,dist.log_prob(raw).sum(-1),critic(obs),reward,(~tr['done']).float()))
            O,A,L,V,R,M = [torch.stack(seq) for seq in zip(*batch)]
            vnext = critic(env.obs())
            adv = torch.zeros_like(R)
            tail = torch.zeros_like(vnext)
            for j in reversed(range(length)):
                delta = R[j]+.99*M[j]*vnext-V[j]
                tail = delta+.99*.95*M[j]*tail
                adv[j] = tail
                vnext = V[j]
            target_v = (adv+V).flatten()
            adv = ((adv-adv.mean())/(adv.std()+1e-8)).flatten()
            O,A,L = O.flatten(0,1),A.flatten(0,1),L.flatten()
        for _ in range(4):
            for ids in torch.randperm(len(L),device=env.dev).split(1024):
                logp = Normal(actor(O[ids]),.25).log_prob(A[ids]).sum(-1)
                ratio = (logp-L[ids]).exp()
                loss_a = -torch.minimum(adv[ids]*ratio,adv[ids]*ratio.clamp(.8,1.2)).mean()
                loss_v = (critic(O[ids])-target_v[ids]).square().mean()
                for model,opt,loss in [(actor,opt_a,loss_a),(critic,opt_v,loss_v)]:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    opt.step()
        steps += length
        updates += 1
    torch.cuda.synchronize()
    stats = dict(checkpoint=mark,rollout_updates=updates,transitions=steps*n,
                 elapsed_s=time.monotonic()-start,actor_source=ck['iteration'],critic_source=saved['it'])
    with (out/'metrics.jsonl').open('a') as f:
        f.write(json.dumps(stats)+'\n')
    torch.save(dict(actor=actor.state_dict(), hidden=ck['hidden']),out/f'ppo-{mark:03}.pt')
    print(stats,flush=True)
