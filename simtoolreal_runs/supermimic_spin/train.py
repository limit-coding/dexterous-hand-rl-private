from isaacgym import gymapi
from pathlib import Path
import json
import os
import torch
from sm import SM, SMCfg

root=Path(__file__).resolve().parent/'run'
root.mkdir(exist_ok=True)
cfg=SMCfg(run_dir=str(root),seed=72017,num_envs=512,eval_lanes=32,buffer_steps=256,
          warmup_steps=72,steps_per_iter=8,wm_only_iters=30,wm_batches=4,wm_window=4,
          wm_batch=384,pi_batch=384,wm_hidden=(384,384,384),hidden=(256,192,128),
          horizon_start=4,horizon=24,horizon_ramp=600,critic_epochs=2,amp=False,
          save_interval=200)
learner=SM(cfg)
latest=root/'latest.pt'

def publish():
    modules={k:getattr(learner,k).state_dict() for k in ('wm','actor','critic')}
    backup=dict(it=learner.it,env_steps=learner.env_steps,modules=modules,
                optimizers={k:v.state_dict() for k,v in learner.opt.items()})
    tmp=root/'latest.partial'
    torch.save(backup,tmp)
    os.replace(tmp,latest)
    path=root/('actor-%06d.pt'%learner.it)
    torch.save(dict(iteration=learner.it,actor=modules['actor'],hidden=cfg.hidden,
                    obs_dim=learner.env.obs_dim),path.with_suffix('.partial'))
    os.replace(path.with_suffix('.partial'),path)

if latest.exists():
    saved=torch.load(latest,map_location=learner.dev)
    for k,v in saved['modules'].items():
        getattr(learner,k).load_state_dict(v)
    for k,v in saved['optimizers'].items():
        learner.opt[k].load_state_dict(v)
    learner.it=saved['it']
    learner.env_steps=saved['env_steps']
    torch.manual_seed(cfg.seed+learner.it)
learner.collect(cfg.warmup_steps)
while not (root/'VERIFIED.json').exists() and not (root.parent/'PAUSED').exists():
    # Explore grasp changes in short episodes first, then collect full-length trajectories.
    if learner.it>=200:
        learner.env.sim.max_episode_length=3001
    learner.collect(cfg.steps_per_iter)
    for i in range(cfg.wm_batches):
        metrics=learner.fit_wm()
    if learner.it>=cfg.wm_only_iters:
        metrics.update(learner.policy_update())
    learner.it+=1
    if learner.it%10==0:
        import math
        metrics.update(iteration=learner.it,sim_steps=learner.env_steps)
        if not all(math.isfinite(v) for v in metrics.values()):
            raise RuntimeError('Nonfinite model update: '+str(metrics))
        if learner.it%50==0:
            metrics.update(learner.fit_wm(holdout=True))
        line=json.dumps(metrics)
        learner.log.write(line+'\n')
        learner.log.flush()
        print(line,flush=True)
    if learner.it in (40,100) or learner.it%cfg.save_interval==0:
        publish()
