"""Check whether the fully observed demonstration policy can perform the pilot task."""
from isaacgym import gymapi,gymtorch
import json
import torch
import numpy as np
from train import RotEnv,EnvCfg,RlPlayer,goals,teach,here,geodesic_angle

@torch.no_grad()
def run():
    offset=np.load(here/'pilot/paired_trace.npz')['jitter_m']
    n=len(offset)
    sim=RotEnv(EnvCfg(n,'cuda:0',episode_steps=510)).sim
    ck=here.parents[1]/'gmh15_sequence/symmetric30/training_loop/checkpoints/45000'
    player=RlPlayer(sim.num_obs,sim.num_acts,str(ck/'config.yaml'),str(ck/'model.pth'),'cuda:0',num_envs=n).player
    ids=torch.arange(n,device='cuda:0')
    sim.reset_idx(ids)
    sim.root_states[:,1,:3]=sim.cube_position+torch.as_tensor(offset,device=ids.device)
    cube_ids=(ids*2+1).int()
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),
                                                gymtorch.unwrap_tensor(cube_ids),n)
    sim.compute_observations()
    phase,score,confirm,streak=(torch.zeros_like(ids) for _ in range(4))
    active=torch.ones_like(ids,dtype=torch.bool)
    dropped=~active
    for t in range(500):
        if t%4==0:
            hit=geodesic_angle(sim.root_states[:,1,3:7],goals(phase)).rad2deg()<5
            confirm=torch.where(hit&active,confirm+1,0)
            change=confirm>=2
            phase+=change.long()
            confirm[change]=0
        _,_,done,info=sim.step(teach(sim,player,phase))
        dropped|=active&info['drop'].bool()
        active &= ~(done.bool()|info['invalid'].bool())
        hit=geodesic_angle(sim.root_states[:,1,3:7],goals(score)).rad2deg()<5
        streak=torch.where(hit&active,streak+1,0)
        change=streak>=3
        score+=change.long()
        streak[change]=0
    row=dict(n=n,seconds=10,true_waypoints=score.tolist(),switches=phase.tolist(),
             full_cycles_survived=int(((score>=5)&active).sum()),drops=int(dropped.sum()))
    (here/'pilot/teacher_check.json').write_text(json.dumps(row,indent=2))
    print(row,flush=True)
if __name__=='__main__':
    run()
