"""Drop a cube over the palm, retained fingers or empty space using the exact filtered training scene."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from common import here,np,spin_sim,torch
import gmh15_task

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    assert Path(gmh15_task.__file__).resolve().parent.name=='palmoff29_src'
    centre=json.loads((Path(os.environ['GMH15_PAD_ASSETS'])/'control.json').read_text())['cube_position']
    xyz=np.array([[-.018,.019,.350],[.024,.151,.350],[.11,-.14,.350]])
    jitter=np.array([[-.001,0,0],[.001,0,0],[0,-.001,0],[0,.001,0]])
    positions=(xyz[:,None,:]+jitter[None,:,:]).reshape(-1,3)
    order=np.random.default_rng(831446).permutation(24).reshape(2,12)
    masked=np.zeros(24,dtype=bool)
    masked[order[1]]=True
    offset=np.empty((24,3))
    offset[order]=positions-np.array(centre)
    with TemporaryDirectory() as tmp:
        for env,key,value in [('GMH15_SUPPORT_MASK','mask',masked),('GMH15_SPAWN_OFFSETS','offset',offset),
                              ('GMH15_FINGER_MATERIALS','mu',np.tile([.1,.65,.5,.5,.35,.5,.8],(24,1)))]:
            path=Path(tmp)/(key+'.npy')
            np.save(path,value)
            os.environ[env]=str(path)
        sim=spin_sim(24,80)
        sim.reset_idx(torch.arange(24,device=sim.root_states.device))
        sim.refresh()
        np.testing.assert_allclose(sim.root_states[:,1,:3].cpu().numpy()[order],np.broadcast_to(positions,(2,12,3)),atol=2e-6)
        np.testing.assert_allclose(sim.root_states[:,1,7:].cpu().numpy(),0.,atol=1e-6)
        states=[sim.root_states[:,1,:].cpu().numpy().copy()[order]]
        forces=[]
        for _ in range(40):
            sim.gym.simulate(sim.sim)
            sim.gym.fetch_results(sim.sim,True)
            sim.refresh()
            states.append(sim.root_states[:,1,:].cpu().numpy().copy()[order])
            forces.append(sim.contact_forces[:,-1].cpu().numpy().copy()[order])
        dt=sim.gym.get_sim_params(sim.sim).dt
        assert abs(dt-.005)<1e-8
        base=here/'run/fusion_palmoff30_probe'
        state=np.stack(states).reshape(41,2,3,4,13)
        force=np.stack(forces).reshape(40,2,3,4,3)
        np.savez_compressed(base.with_suffix('.npz'),state=state,force=force,order=order,dt=dt,xyz=xyz,jitter=jitter)
        peak=np.linalg.norm(force,axis=-1).max(0)
        final_z=state[-1,:,:,:,2]
        # Evaluate from archived raw evidence even if a criterion fails.
        out=dict(scene_sha256=sha(gmh15_task.__file__),filter_sha256=sha(Path(gmh15_task.__file__).with_name('collision_pair.py')),
                 seed=831446,dt=dt,positions=xyz.tolist(),site=['palm','fingers','air'],modes=['normal','suppressed'],
                 final_z_m=final_z.tolist(),peak_force_N=peak.tolist())
        out['checks']=dict(air_no_contact=bool((peak[:,2]<.02).all()),air_free_fall=bool(((final_z[:,2]>.145)&(final_z[:,2]<.165)).all()),
            palm_normal_stops=bool((final_z[0,0]>final_z[0,2]+.065).all() and (peak[0,0]>1).all()),
            palm_suppressed_free_fall=bool((abs(final_z[1,0]-final_z[1,2])<.002).all() and (peak[1,0]<.02).all()),
            fingers_both_stop=bool((final_z[:,1]>final_z[:,2]+.055).all() and (peak[:,1]>1).all()))
        base.with_suffix('.json').write_text(json.dumps(out,indent=2))
        print(out['checks'],flush=True)
        assert all(out['checks'].values())
if __name__=='__main__':
    main()
