"""Open-loop prediction of recorded PPO controls, on off-palm PPO behaviour."""
from isaacgym import gymapi
import json
from pathlib import Path
import sys
import numpy as np
import torch
here=Path(__file__).resolve().parent
root=here.parents[2]
sys.path.insert(0,str(root))
from physics import RotEnv,EnvCfg
from sm import SM
from nets import Actor, WorldModel
from rot import so3_log
from deployment.rl_player import RlPlayer
from surface_reward import SurfaceDistance

@torch.no_grad()
def run():
    torch.manual_seed(401762)
    sm_policy = "--sm" in sys.argv
    n=32
    env=RotEnv(EnvCfg(n,'cuda:0',episode_steps=3000))
    # Reuse the training implementation of the normalized world-model features.
    sm=SM.__new__(SM)
    sm.env=env
    width=sm.features(env.state(),env.target).shape[1]
    sm.wm=WorldModel(width,42,(384,384,384),False).to(env.dev)
    saved=torch.load(root/'run/latest.pt',map_location=env.dev)
    sm.wm.load_state_dict(saved['modules']['wm'])
    base=root.parent/'stable60_v2'
    cfg=base/'run/runs/00_GMH15CubeV2_measured7_s0/config.yaml'
    sim=env.sim
    if sm_policy:
        ck=torch.load(root/'run/actor-024400.pt',map_location=env.dev)
        actor=Actor(env.obs_dim,7,hidden=ck['hidden']).to(env.dev)
        actor.load_state_dict(ck['actor'])
        actor.eval()
    else:
        player=RlPlayer(sim.num_obs,sim.num_acts,str(cfg),str(base/'checks/28600/model.pth'),'cuda:0',num_envs=n)
    co=torch.full((n,1),50.,device=env.dev)
    history={key:[] for key in ['x','next','input','load','invalid']}
    dead=torch.zeros(n,device=env.dev,dtype=torch.bool)
    for t in range(500):
        obs=torch.cat((sim.obs_buf.clamp(-sim.clip_obs,sim.clip_obs),co),-1)
        a=actor(env.obs()) if sm_policy else player.player.get_action(obs,is_deterministic=True).reshape(n,7)
        tr=env.step(a)
        dead=dead | tr['done'] | tr['bad']
        history['x'].append(tr['x0'])
        history['next'].append(tr['x1'])
        history['input'].append(tr['tgt1'])
        history['load'].append(sim.contact_forces[:,sim.tip_indices].norm(dim=-1)>.05)
        history['invalid'].append(dead)
    h={k:torch.stack(v) for k,v in history.items()}
    gap=SurfaceDistance()
    def measure(x):
        return gap.measure(x[:,30:42].cpu().numpy())[0]*1000
    results=[]
    for horizon in (4,20):
        frames=torch.arange(50,500-horizon+1,2,device=env.dev)
        pred=h['x'][frames].reshape(-1,48)
        for j in range(horizon):
            pred=sm.wm_step(pred,h['input'][frames+j].reshape(-1,7))
        end=frames+horizon-1
        truth=h['next'][end].reshape(-1,48)
        real_gap=measure(truth)
        pred_gap=measure(pred)
        rot=so3_log(pred[:,33:42].reshape(-1,3,3) @ truth[:,33:42].reshape(-1,3,3).transpose(-1,-2)).norm(dim=-1)
        m=~h['invalid'][end].flatten().cpu().numpy()
        f0,f1,f2=[h['load'][end-k] for k in (2,1,0)]
        gain=((~f0)&(~f1)&f2).any(-1) & (f0&f1&f2).any(-1)
        steady=(f0==f1).all(-1) & (f1==f2).all(-1) & f2.any(-1)
        for label,mask in [('all',np.ones(len(m),bool)),('tip_loaded',gain.flatten().cpu().numpy()),('steady',steady.flatten().cpu().numpy()),('within_1mm_of_threshold',np.abs(real_gap-2)<=1)]:
            mask=mask&m
            if not mask.any(): continue
            error=np.abs(pred_gap[mask]-real_gap[mask])
            results.append(dict(horizon=horizon,group=label,windows=int(mask.sum()),
                true_gap_mm=float(np.median(real_gap[mask])),pred_gap_mm=float(np.median(pred_gap[mask])),
                gap_mae_median_mm=float(np.median(error)),gap_p90_mm=float(np.percentile(error,90)),
                threshold_disagreement=float(np.mean((real_gap[mask]>=2)!=(pred_gap[mask]>=2))),
                rot_median_deg=float(np.median(np.degrees(rot.cpu().numpy()[mask])))))
    report=dict(wm_iteration=saved['it'],policy=('base_sm_24400' if sm_policy else 'ppo_28600'),trials=n,seconds=10,seed=401762,rows=results)
    (here/('world_model_check_base.json' if sm_policy else 'world_model_check.json')).write_text(json.dumps(report,indent=2))
    print(report)
run()
