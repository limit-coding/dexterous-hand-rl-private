from common import *
from isaacgym import gymtorch
import argparse
import json
from scipy.spatial.transform import Rotation as R

def evaluate(args):
    th='cuda:0'
    names=args.models.split(',')
    n=args.n
    sim=spin_sim(n*len(names),args.steps+10)
    models=[]
    for name in names:
        if name.startswith('adaptive'):
            from adaptive import StrokeController
            checkpoint=name.split('_muted')[0]
            prefix=checkpoint.rstrip('0123456789')
            spec=json.loads((here/'run'/(prefix+'_params.json')).read_text())
            controller=StrokeController(spec,n,th)
            controller.model.load_state_dict(torch.load(here/'run'/(checkpoint+'.pt')))
            controller.model.eval()
            def m(h, c=controller, mute=name.endswith('_muted')):
                if t % 4 == 0:
                    if mute:
                        h=h.clone()
                        h[:,:,-5:]=0
                    c.res=c.model(c.observe(h))
                return c.command(h)
        else:
            m=SpinHand(not name.startswith('enc')).cuda().eval()
            m.load_state_dict(torch.load(here/'run'/(name+'.pt')))
        models.append(m)
    ids=torch.arange(sim.num_envs,device=th)
    sim.reset_idx(ids)
    offsets=np.random.default_rng(args.seed).uniform(-.0005,.0005,(n,3))
    sim.root_states[:,1,:3]=sim.cube_position+torch.tensor(np.tile(offsets,(len(names),1)),device=th)
    idx=(2*ids+1).int()
    sim.gym.set_actor_root_state_tensor_indexed(sim.sim,gymtorch.unwrap_tensor(sim.root_states),gymtorch.unwrap_tensor(idx),len(ids))
    sim.compute_observations()
    live=torch.ones_like(ids,dtype=torch.bool)
    drops=torch.zeros_like(live);invalid=torch.zeros_like(live)
    hand=Hand(sim)
    truth=[];joints=[];deltas=[];contact=[]
    for t in range(args.steps):
        h=hand.read()
        a=torch.cat([m(h[i*n:(i+1)*n]) for i,m in enumerate(models)])
        _,_,done,info=sim.step(a)
        deltas.append(torch.where(live,info['rotation_toward_goal'],0.).cpu().numpy().copy())
        drops|=live&info['drop'].bool()
        invalid|=live&info['invalid'].bool()
        live &= ~(done.bool()|info['invalid'].bool())
        truth.append(sim.root_states[:,1,:7].cpu().numpy().copy())
        if args.trace:
            joints.append(sim.dof_states[:,sim.canonical_indices,0].cpu().numpy().copy())
            contact.append(sim.contact_forces[:,sim.tip_indices].norm(dim=-1).cpu().numpy().copy())
        if (t+1)%1000==0:print('steps',t+1,flush=True)
    pose=np.array(truth)
    ds=np.array(deltas)
    output={}
    for i,name in enumerate(names):
        block=slice(i*n,(i+1)*n)
        d=ds[:,block]
        s=score(d,drops[block].cpu().numpy(),invalid[block].cpu().numpy(),live[block].cpu().numpy())
        output[name]=s
        print(name,sum(s['passed']),sum(s['drops']),float(np.median(s['turns'])),float(np.median(s['min2'])),flush=True)
        # Independent pose-to-pose computation with external CPU code.
        q=np.concatenate((np.tile([0.,0.,0.,1.],(1,n,1)),pose[:,block,3:]),axis=0)
        r=R.from_quat(q.reshape(-1,4))
        dx=(r[n:]*r[:-n].inv()).as_rotvec().reshape(args.steps,n,3)[:,:,0]
        center=sim.cube_position.cpu().numpy()
        position=pose[:,block,:3]
        escaped=((np.linalg.norm(position-center,axis=2)>.11)|(position[:,:,2]<.18)).any(0)
        rescore=score(dx,escaped,np.logical_not(np.isfinite(pose[:,block]).all(axis=(0,2))),np.ones(n,bool))
        np.testing.assert_array_equal(rescore['passed'],s['passed'])
        np.testing.assert_allclose(np.array(s['turns'])[~escaped],np.array(rescore['turns'])[~escaped],atol=.002)
    p=here/'run'/args.output
    p.with_suffix('.json').write_text(json.dumps(dict(seed=args.seed,n=n,steps=args.steps,results=output)))
    if args.trace:
        np.savez_compressed(p.with_suffix('.npz'),pose=pose,joints=joints,forces=contact,offsets=offsets)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--models',required=True);p.add_argument('--n',type=int,default=12)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--output',required=True);p.add_argument('--trace',action='store_true')
    with torch.no_grad():evaluate(p.parse_args())
