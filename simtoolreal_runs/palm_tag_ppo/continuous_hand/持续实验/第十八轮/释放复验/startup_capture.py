"""Record the first 4.2 s of each matched arm and its first termination for visual review."""
from common import here,np,torch

def observe(experiment,sim,layout):
    args=experiment.args
    ids=torch.as_tensor(layout.ravel(),device=sim.root_states.device)
    length=210
    pose=np.empty((length,*layout.shape,7),np.float32)
    angles=np.empty((length,*layout.shape,15),np.float32)
    forces=np.empty((length,*layout.shape,5),np.float32)
    targets=np.empty((length,*layout.shape,7),np.float32)
    drop=np.zeros((length,*layout.shape),np.bool_)
    post=sim.post_physics_step
    index=0
    def record():
        nonlocal index
        post()
        if index>=length:
            return
        def snapshot(tensor):
            return tensor[ids].detach().cpu().numpy().reshape(*layout.shape,-1)
        pose[index]=snapshot(sim.root_states[:,1,:7])
        angles[index]=snapshot(sim.dof_states[:,sim.canonical_indices,0])
        forces[index]=snapshot(experiment.held.expm1())
        targets[index]=snapshot(sim.motor_targets)
        drop[index]=snapshot(sim.extras['drop'].bool()).squeeze(-1)
        index+=1
        if index==length:
            np.savez_compressed(here/'run'/(args.out+'_startup.npz'),pose=pose,joints=angles,
                                feedback_N=forces,target=targets,drop=drop,layout=layout,seed=args.seed)
    sim.post_physics_step=record

def capture_decisions(ctrl,args,layout):
    """Save actor-visible input before executing the motor reference at each chosen time."""
    reference=ctrl.reference
    ids=torch.as_tensor(layout,device=ctrl.phase.device)
    ticks=(30,40,50,60)
    frames=[]
    def capture(history):
        tick=ctrl.t+30
        if tick in ticks:
            frames.append(history[ids].detach().cpu().numpy().copy())
            if tick==ticks[-1]:
                np.savez_compressed(here/'run'/(args.out+'_decisions.npz'),history=np.asarray(frames),
                                    ticks=ticks,layout=layout,seed=args.seed)
        return reference(history)
    ctrl.reference=capture
