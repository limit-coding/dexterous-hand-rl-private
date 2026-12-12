"""Matched simulation trials. Only the palm image supervisor can change visual-group commands."""
from isaacgym import gymapi, gymtorch
from pathlib import Path
import json
import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
from train import RotEnv, EnvCfg, here
from student import HandStudent, refresh_history
from camera import PalmCamera

TARGETS = np.array([15., 0., -15., 0.])
GROUPS = ['encoder_oracle', 'touch_oracle', 'encoder_palm', 'touch_palm']
N = 8


def error(q, phase, zero):
    goal = R.from_euler('x', TARGETS[phase % 4], degrees=True) * R.from_quat(zero)
    return np.degrees((goal.inv()*R.from_quat(q)).magnitude())


@torch.no_grad()
def evaluate():
    cv2.setNumThreads(1)
    count = N*len(GROUPS)
    torch.manual_seed(61719)
    sim = RotEnv(EnvCfg(count,'cuda:0',episode_steps=510)).sim
    ids = torch.arange(count,device='cuda:0')
    sim.reset_idx(ids)
    rng = np.random.RandomState(31128)
    jitter = rng.uniform(-.0005,.0005,(N,3))
    sim.root_states[:,1,:3] = sim.cube_position+torch.as_tensor(np.tile(jitter,(4,1)),device='cuda:0')
    cube_ids=(ids*2+1).int()
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),gymtorch.unwrap_tensor(cube_ids),count)
    sim.compute_observations()
    out = here/'pilot'
    models = []
    for name in ('plain','tactile'):
        m = HandStudent().cuda().eval()
        m.load_state_dict(torch.load(out/(name+'.pt')))
        models.append(m)
    cam = PalmCamera('/tmp/lc_gmh15/code/assets/gmh15',here.parent/'yellow_tags_54mm.json')
    touch = np.repeat([False, True, False, True], N)
    visual = np.repeat([False, False, True, True], N)
    phase = np.zeros(count,int)
    true_phase = phase.copy()
    evidence = phase.copy()
    true_evidence = phase.copy()
    last = np.full(count,-10000)
    origin = np.tile([0.,0.,0.,1.],(count,1))
    zero = origin.copy()
    active = np.ones(count,bool)
    drops = np.zeros(count,bool)
    history = force = None
    logs = {key:[] for key in ('pose','joints','act','encoder','force','active','phase','fix','hold','switch','error')}
    for t in range(500):
        pose = sim.root_states[:,1,:7].cpu().numpy().copy()
        joints = sim.dof_states[:,sim.canonical_indices,0].cpu().numpy().copy()
        fixes = np.full((count,7),np.nan)
        switch = np.zeros(count,bool)
        old_phase = phase.copy()
        if t % 4 == 0:
            for j in np.flatnonzero(active):
                if visual[j]:
                    pixels = cam.rgb(joints[j],pose[j,:3],pose[j,3:])
                    fix,_ = cam.estimate(pixels)
                    if fix is None:
                        evidence[j] = 0
                        continue
                    fixes[j] = fix
                    q = fix[3:]
                else:
                    q = pose[j,3:]
                if last[j] < 0:
                    zero[j] = q
                last[j] = t
                e = error(q,phase[j],zero[j])
                evidence[j] = evidence[j]+1 if e<5 else 0
                if evidence[j]>=2:
                    switch[j] = True
                    phase[j] += 1
                    evidence[j] = 0
        history, force = refresh_history(sim,history,force,t)
        cmd = torch.as_tensor(phase,device='cuda:0')
        act = torch.empty(count,7,device='cuda:0')
        for i,m in enumerate(models):
            mask = torch.as_tensor(touch == bool(i), device='cuda:0')
            act[mask] = m(history[mask],cmd[mask],bool(i))
        held = (t-last >= 16) | ~active
        act[torch.as_tensor(held,device='cuda:0')] = 0
        full_error = error(pose[:,3:],old_phase,origin)
        for key,value in [('pose',pose),('joints',joints),('act',act.cpu().numpy()),
                          ('encoder',history[:,-1,:7].cpu().numpy()),('force',force.cpu().numpy()),
                          ('active',active.copy()),('phase',phase.copy()),('fix',fixes),
                          ('hold',held),('switch',switch),('error',full_error)]:
            logs[key].append(value)
        _,_,done,info = sim.step(act)
        valid = active & ~info['invalid'].bool().cpu().numpy() & ~done.bool().cpu().numpy()
        e = error(sim.root_states[:,1,3:7].cpu().numpy(),true_phase,origin)
        true_evidence = np.where(valid & (e<5),true_evidence+1,0)
        reached = true_evidence>=3
        true_phase += reached
        true_evidence[reached] = 0
        drops |= active & info['drop'].bool().cpu().numpy()
        active = valid
    cam.renderer.close()
    logs = {k:np.array(v) for k,v in logs.items()}
    np.savez_compressed(out/'paired_trace.npz',**logs, jitter_m=jitter)
    rows = []
    for g,name in enumerate(GROUPS):
        sl = slice(g*N,(g+1)*N)
        switches = logs['switch'][:,sl]
        err = logs['error'][:,sl][switches]
        row = dict(group=name,n=N,cycle=int(((true_phase[sl]>=5)&active[sl]).sum()),
                   true_waypoints=true_phase[sl].tolist(), drops=int(drops[sl].sum()),survived=int(active[sl].sum()),
                   switches=int(switches.sum()), error_at_switch_median_deg=float(np.median(err)) if len(err) else None,
                   switches_outside_5deg=int((err>=5).sum()))
        if g>=2:
            seen = np.isfinite(logs['fix'][::4,sl,0])
            live = logs['active'][::4,sl]
            gaps=[]
            for j in range(N):
                seq = seen[:,j][live[:,j]]
                hits = np.r_[-1,np.flatnonzero(seq),len(seq)]
                gaps.append(round(float(np.max(np.diff(hits)-1)*.08),2))
            row.update(fix_fraction=seen.sum()/live.sum(),gap_max_by_trial_s=gaps,
                       held_fraction=float((logs['hold'][:,sl]&logs['active'][:,sl]).sum()/logs['active'][:,sl].sum()))
        rows.append(row)
    (out/'paired.json').write_text(json.dumps(rows,indent=2))
    print(rows,flush=True)
if __name__ == '__main__':
    evaluate()
