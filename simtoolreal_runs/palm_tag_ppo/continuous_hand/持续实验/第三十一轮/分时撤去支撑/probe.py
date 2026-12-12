"""Test runtime removal before impact and while loaded using palm, finger and air drops."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from common import here,np,torch,spin_sim
from filters31 import set_cube
import gmh15_task

def probe():
    assert Path(gmh15_task.__file__).resolve().parent.name=='window31_src'
    centre=json.loads((Path(os.environ['GMH15_PAD_ASSETS'])/'control.json').read_text())['cube_position']
    site=np.array([[-.018,.019,.350],[.024,.151,.350],[.11,-.14,.350]])
    shifts=np.array([[-.001,0,0],[.001,0,0],[0,-.001,0],[0,.001,0]])
    xyz=(site[:,None,:]+shifts[None,:,:]).reshape(12,3)
    rng=np.random.default_rng(758634)
    xyz[:,:2]+=rng.uniform(-.00025,.00025,(12,2))
    order=rng.permutation(60).reshape(5,12)
    mask=np.zeros(60,dtype=bool)
    mask[order[1]]=True
    offsets=np.empty((60,3))
    offsets[order]=xyz-np.asarray(centre)
    with TemporaryDirectory() as tmp:
        for var,key,v in [('GMH15_SUPPORT_MASK','mask',mask),('GMH15_SPAWN_OFFSETS','pos',offsets),
                ('GMH15_FINGER_MATERIALS','mu',np.tile([.1,.65,.5,.5,.35,.5,.8],(60,1)))]:
            file=Path(tmp)/(key+'.npy')
            np.save(file,v)
            os.environ[var]=str(file)
        sim=spin_sim(60,80)
        sim.reset_idx(torch.arange(60,device=sim.root_states.device))
        sim.refresh()
        np.testing.assert_allclose(sim.root_states[:,1,:3].cpu().numpy()[order],np.broadcast_to(xyz,(5,12,3)),atol=2e-6)
        z=[sim.root_states[:,1,2].cpu().numpy().copy()[order]]
        f=[]
        for tick in range(56):
            if tick in (14,40):
                for a,ids in enumerate(order[:4]):
                    off=a==1 or (a==2 and tick>=14) or (a==3 and tick>=40)
                    for i in ids:
                        env=sim.envs[i]
                        set_cube(sim.gym,env,sim.gym.find_actor_handle(env,'cube'),off)
            sim.gym.simulate(sim.sim)
            sim.gym.fetch_results(sim.sim,True)
            sim.refresh()
            z.append(sim.root_states[:,1,2].cpu().numpy().copy()[order])
            f.append(sim.contact_forces[:,-1].norm(dim=-1).cpu().numpy().copy()[order])
        z=np.stack(z).reshape(57,5,3,4)
        f=np.stack(f).reshape(56,5,3,4)
        dest=here/'run/fusion_window31_load_check'
        np.savez_compressed(dest.with_suffix('.npz'),z=z,force=f,order=order,site=site,shifts=shifts)
        raised=z[40,:,0]-z[40,:,2]
        checks=dict(initial_off=np.max(abs(raised[1]))<.002,before_impact_off=np.max(abs(raised[2]))<.002,
            normal_contact=np.min(raised[[0,3,4]])>.065,finger_contact=np.min(z[40,:,1]-z[40,:,2])>.055,
            air_no_contact=np.max(f[:40,:,2])<.02,sham_normal=np.max(abs(z[:57,0,0]-z[:57,4,0]))<.003,
            loaded_released=np.min(z[40,3,0]-z[-1,3,0])>.023 and np.max(f[42:,3,0])<.1,
            loaded_before_switch=np.min(f[28:40,3,0].sum(0)*.005)>.005,
            loaded_sham_held=np.min(z[-1,0,0]-z[-1,3,0])>.023 and np.min(f[40:56,0,0].sum(0)*.005)>.015)
        report=dict(checks={k:bool(v) for k,v in checks.items()},modes=['sham','static_off','off70ms','off200ms','untouched'],
            raised_200ms_mm=(1000*raised.mean(1)).tolist(),palm_descent_last80ms_mm=(1000*(z[40,:,0]-z[-1,:,0]).mean(1)).tolist())
        dest.with_suffix('.json').write_text(json.dumps(report,indent=2))
        print(report,flush=True)
        assert all(checks.values())
if __name__=='__main__':
    probe()
