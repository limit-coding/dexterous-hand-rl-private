"""Independent impulse check with the same GPU scene and cube in free flight."""
import os
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from common import here,np,spin_sim,torch
from pulse import PulseGym
with TemporaryDirectory() as tmp:
    site=np.array([.16,-.13,.45])
    centre=json.loads((Path(os.environ['GMH15_PAD_ASSETS'])/'control.json').read_text())['cube_position']
    for key,name,value in [('GMH15_SPAWN_OFFSETS','offset',np.tile(site-centre,(15,1))),
        ('GMH15_FINGER_MATERIALS','mu',np.tile([.1,.65,.5,.5,.35,.5,.8],(15,1)))]:
        p=Path(tmp)/(name+'.npy')
        np.save(p,value)
        os.environ[key]=str(p)
    sim=spin_sim(15,40)
    sim.reset_idx(torch.arange(15,device=sim.root_states.device))
    sim.refresh()
    proxy=PulseGym(sim)
    force=np.tile([0.,.15,-.15,.30,-.30],3)
    proxy.arm(torch.tensor(force,dtype=sim.root_states.dtype,device=sim.root_states.device))
    mass=np.array([sim.gym.get_actor_rigid_body_properties(e,sim.gym.find_actor_handle(e,'cube'))[0].mass for e in sim.envs])
    xs=[sim.root_states[:,1,7].cpu().numpy().copy()]
    torques=[]
    contacts=[]
    for t in range(12):
        proxy.simulate(sim.sim)
        sim.gym.fetch_results(sim.sim,True)
        sim.refresh()
        xs.append(sim.root_states[:,1,7].cpu().numpy().copy())
        contacts.append(sim.contact_forces[:,proxy.cube].abs().max().item())
        torques.append(sim.root_states[:,1,10:].abs().max().item())
    measured=np.array(xs)-xs[0]
    target=np.outer(np.minimum(np.arange(13),8)*proxy.dt,force/mass)
    error=float(np.max(abs(measured-target)))
    result=dict(force_N=force.tolist(),mass_kg=mass.tolist(),expected_v_after_8=target[8].tolist(),measured_v_after_8=measured[8].tolist(),
        max_speed_error_m_s=error,angular_max_rad_s=max(torques),contact_max_N=max(contacts),calls=proxy.applied,duration=proxy.elapsed)
    assert error<.001 and max(torques)<.001 and max(contacts)<.01 and proxy.applied==8
    (here/'run/fusion_pulse30_calibration.json').write_text(json.dumps(result,indent=2))
    print('verified cube impulse, maximum speed error',error)
