"""Bounded finger-driven rotation pilot. Warm start from the verified spin actor."""
from isaacgym import gymapi
import argparse
import json
import math
from pathlib import Path
import sys
import time

import torch

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0, str(root))
from sm import SM, SMCfg

start = time.monotonic()
parser = argparse.ArgumentParser()
parser.add_argument('--surface', action='store_true')
parser.add_argument('--short-horizon',action='store_true')
args = parser.parse_args()
if args.short_horizon and not args.surface:
    parser.error('--short-horizon requires --surface')
out = here / ('surface/run' if args.surface else 'trial01')
if args.short_horizon:
    out = here/'surface/short'
out.mkdir(exist_ok=False)
cfg = SMCfg(run_dir=str(out), seed=541203, num_envs=256, eval_lanes=16,
            wm_hidden=(384,384,384), hidden=(256,192,128), actor_lr=4e-5,
            wm_lr=8e-5, wm_batch=256, wm_window=4, wm_batches=2, amp=False,
            pi_batch=256, horizon=4 if args.short_horizon else 20, critic_epochs=2, buffer_steps=256,
            warmup_steps=72, steps_per_iter=8, max_iters=120, env=dict(episode_steps=3000))
learner = SM(cfg)
saved = torch.load(root/'run/latest.pt', map_location=learner.dev)
for key in ('wm', 'critic'):
    getattr(learner, key).load_state_dict(saved['modules'][key])
actor = torch.load(root/'run/actor-024400.pt', map_location=learner.dev)
learner.actor.load_state_dict(actor['actor'])
learner.it = actor['iteration']
original_reward = learner.env.reward_terms
# A soft position cue from a successful off-palm PPO trajectory, in world metres.
anchor = torch.tensor([.0027, .0705, .2903], device=learner.dev)
if args.surface:
    from surface.surface_reward import SurfaceDistance
    surface = SurfaceDistance()

def reward(x, x1, action, goal):
    score, spin, margin, _ = original_reward(x, x1, action, goal)
    if args.surface:
        # Signed metres; above 2 mm there is no further incentive to lift.
        penalty = 1000 * (.002 - surface(x1[:,30:42])).clamp_min(0)
    else:
        penalty = 180 * torch.linalg.vector_norm(x1[...,30:33] - anchor, dim=-1)
    acceleration = (x1[...,15:30] - x[...,15:30]) / .02
    effort = torch.log1p((acceleration / 50).square()).mean(-1)
    return score - penalty - .08 * effort, spin, margin, None
learner.env.reward_terms = reward
learner.collect(cfg.warmup_steps)
for step in range(1, cfg.max_iters + 1):
    learner.collect(cfg.steps_per_iter)
    for _ in range(cfg.wm_batches):
        wm = learner.fit_wm()
    stats = dict(**wm, **learner.policy_update())
    if not all(math.isfinite(v) for v in stats.values()):
        raise RuntimeError(str(stats))
    learner.it += 1
    if step % 20 == 0:
        torch.cuda.synchronize()
        stats.update(update=step, actor_source=actor['iteration'], wm_critic_source=saved['it'],
                     transitions=learner.env_steps, elapsed_s=time.monotonic()-start)
        learner.log.write(json.dumps(stats)+'\n')
        learner.log.flush()
        print(stats, flush=True)
        torch.save(dict(actor=learner.actor.state_dict(), hidden=cfg.hidden, update=step),
                   out / f'pilot-{step:03}.pt')
