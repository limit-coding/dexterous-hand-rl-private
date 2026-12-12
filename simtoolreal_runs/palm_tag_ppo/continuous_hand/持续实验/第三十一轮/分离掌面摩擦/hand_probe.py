"""Check the compound cube with the actual hand under gravity, including the stock reference."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
from common import here,np,torch,spin_sim
import gmh15_task

def run():
    assert Path(gmh15_task.__file__).resolve().parent.name=='friction31_src'
    centre=json.loads((Path(os.environ['GMH15_PAD_ASSETS'])/'control.json').read_text())['cube_position']
    xyz=np.array([[-.018,.019,.350],[.024,.151,.350],[.11,-.14,.350]])
    rng=np.random.default_rng(179354)
    positions=np.repeat(xyz,6,axis=0)
    positions[:,:2]+=rng.uniform(-.0009,.0009,(18,2))
    order=rng.permutation(72).reshape(4,18)
    modes=np.empty(72,dtype=int)
    modes[order]=np.arange(4)[:,None]
    offsets=np.empty((72,3))
    offsets[order]=positions-np.array(centre)
    with TemporaryDirectory() as tmp:
        for key,name,v in [('GMH15_PAIR_MODE','mode',modes),('GMH15_SPAWN_OFFSETS','pos',offsets),
                ('GMH15_FINGER_MATERIALS','mat',np.tile([.1,.65,.5,.5,.35,.5,.8],(72,1)))]:
            path=Path(tmp)/(name+'.npy')
            np.save(path,v)
            os.environ[key]=str(path)
        sim=spin_sim(72,80)
        sim.reset_idx(torch.arange(72,device=sim.root_states.device))
        sim.refresh()
        p=[sim.root_states[:,1,:7].cpu().numpy().copy()[order]]
        forces=[]
        for t in range(40):
            sim.gym.simulate(sim.sim)
            sim.gym.fetch_results(sim.sim,True)
            sim.refresh()
            p.append(sim.root_states[:,1,:7].cpu().numpy().copy()[order])
            forces.append(sim.contact_forces[:,-1].norm(dim=-1).cpu().numpy().copy()[order])
        pose=np.stack(p).reshape(41,4,3,6,7)
        f=np.stack(forces).reshape(40,4,3,6)
        gap=pose[-1,:,:,:,2]-pose[-1,:,2:3,:,2]
        peak=f.max(0)
        checks=dict(air_free_fall=np.max(abs(pose[-1,:,2,:,2]-.153))<.002 and peak[:,2].max()<.02,
            solid_support_all_three=gap[:3,0].min()>.065 and peak[:3,0].min()>1,
            removed_passes=np.max(abs(gap[3,0]))<.002 and peak[3,0].max()<.02,
            finger_kept_all=gap[:,1].min()>.055 and peak[:,1].min()>1,
            unchanged_finger_height=np.max(abs(pose[-1,:,1,:,2]-pose[-1,:1,1,:,2]))<.004)
        dest=here/'run/fusion_friction31_hand_probe'
        np.savez_compressed(dest.with_suffix('.npz'),pose=pose,force=f,layout=order)
        report=dict(seed=179354,n=6,mode=['stock','dual_normal','normal_only','unsupported'],sites=['palm','finger','air'],
            mean_z_mm=(1000*pose[-1,:,:,:,2].mean(2)).tolist(),checks={k:bool(v) for k,v in checks.items()})
        dest.with_suffix('.json').write_text(json.dumps(report,indent=2))
        print(report,flush=True)
        assert all(checks.values())
if __name__=='__main__':run()
