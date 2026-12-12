"""Fit the stroke period and shape while retaining encoder control and tactile handoffs under a count-rate bound."""
import argparse
import json
from common import here, np, torch
from cube_dynamics import set_cube_dynamics
from matched_handoff import compare
from motor_slew import CountLimiter
from train_grasp_transition import GraspTransition


class PlannedTransition(GraspTransition):
    def __init__(self,params,device,weights,plan,index):
        super().__init__(params,device,weights)
        self.residual=torch.as_tensor(plan,device=device,dtype=torch.float32)
        self.curve_index=torch.as_tensor(index,device=device)
        self.num_samples=self.residual.shape[1]

    def reference(self,h):
        phase=self.phase.remainder(1.)*self.num_samples
        lo=phase.long()
        hi=(lo+1)%self.num_samples
        correction=torch.lerp(self.residual[self.curve_index,lo],self.residual[self.curve_index,hi],(phase-lo)[:,None])
        blend=((self.t*.02-self.p[:,7])/.4).clamp(0,1)
        original=super().reference(h)
        return (original+blend[:,None]*correction).clamp(0,1)


def candidates(args,root):
    base=np.array([1.,1.,0.,0.,0.])
    if args.mode=='limits':
        return [base]*3,[np.inf,8000.,4500.]
    prior=None if not args.previous else json.loads((root/args.previous).read_text())['ranking']
    if args.mode=='validate':
        chosen=next(r['adjustment'] for r in prior if not np.array_equal(r['adjustment'],base))
        return [base,base,chosen,base,chosen],[np.inf,8000.,8000.,4500.,4500.]
    if args.mode=='select':
        opts=[base]+[np.array(r['adjustment']) for r in prior if not np.array_equal(r['adjustment'],base)][:4]
    else:
        rng=np.random.default_rng(np.random.SeedSequence([args.seed,461]))
        anchors=np.array([base,[.72,1.,0.,0.,0.],[.85,.85,0.,0.,0.]])
        if prior is None:
            center=np.array([.78,.95,0.,0.,0.])
            scale=np.array([.14,.13,.035,.035,.055])
        else:
            elite=np.array([r['adjustment'] for r in prior[:4]])
            anchors=np.vstack((base,elite[0]))
            center=elite.mean(0)
            scale=np.maximum(elite.std(0),[.055,.045,.015,.015,.022])
        draws=rng.normal(center,scale,(args.population-len(anchors),5))
        opts=list(np.vstack((anchors,np.clip(draws,[.48,.60,-.08,-.08,-.12],[1.1,1.2,.08,.08,.12]))))
    return opts,[8000.]*len(opts)


def run(args):
    root=here/'run'
    cal=json.loads((root/'motor_counts11.json').read_text())
    estimate=json.loads((root/'printed_cube_inertia.json').read_text())
    weights=json.loads((root/'entry_library8.json').read_text())['weights'][1]
    curve_ids=None
    if args.mode.startswith('curve_'):
        curve_spec=json.loads((root/'projected_motor11.json').read_text())
        curves=curve_spec['rows']
        if args.mode=='curve_screen':
            pairs=[(i,projected) for i in range(len(curves)) for projected in (False,True)]
        else:
            screened=json.loads((root/args.previous).read_text())['ranking']
            winner=max((r for r in screened if r['projected']),key=lambda r:r['objective'])
            chosen=winner['curve']
            pairs=[(0,False),(chosen,False),(chosen,True)]
            pairs=list(dict.fromkeys(pairs))
        curve_ids=[i+1 if on else 0 for i,on in pairs]
        plans=np.asarray([np.zeros_like(curves[0]['residual'])]+[r['residual'] for r in curves])
        adjustments=[[curves[i]['frequency_scale'],1.,0.,0.,0.] for i,on in pairs]
        rates=[8000.]*len(pairs)
    else:
        adjustments,rates=candidates(args,root)
    audits=[]
    targets=[]
    saved_layout=[]
    def configure(sim,layout):
        assert abs(float(sim.cfg['env']['actionDelta'])-.025)<1.e-7 and sim.control=='measured7' and sim.action_mode!='residual'
        actual=np.degrees(sim.upper[sim.canonical_indices[:3]].cpu().numpy())
        np.testing.assert_allclose(actual,[109.2,63.,84.3],atol=.02)
        mass=estimate['slicer_mass_g']*.001
        moment=mass*.054**2/6*np.array(estimate['diag_ratios_to_uniform'])
        set_cube_dynamics(sim,[layout.ravel()],[mass],[moment])
    def policy(params,device,layout):
        saved_layout.append(layout.copy())
        rate=np.empty(len(params))
        for ids,a,s in zip(layout,adjustments,rates):
            rate[ids]=s
            params[ids,0]*=a[0]
            params[ids,1]*=a[1]
            params[ids,2]+=a[2]
            params[ids,3]+=a[3]
            params[ids,5]+=a[4]
        limiter=CountLimiter(cal,rate,device)
        w=np.tile(weights,(len(params),1))
        if curve_ids is None:
            ctrl=GraspTransition(params,device,w)
        else:
            index=np.zeros(len(params),int)
            for ids,kind in zip(layout,curve_ids):
                index[ids]=kind
            ctrl=PlannedTransition(params,device,w,plans,index)
        tick=0
        def command(obs):
            nonlocal tick
            tick+=1
            if args.mode in ('limits','validate','curve_validate'):
                targets.append(((obs[:,-1,7:14]+1)*.5).cpu().numpy().copy())
            if tick<=30:
                return torch.zeros((len(params),7),device=device)
            current=(obs[:,-1,7:14]+1)*.5
            act=ctrl(obs)
            sent=limiter.apply(current,act)
            if tick in (31,80,130,250,500,1500,3000):
                before=current.cpu().numpy()
                after=before+sent.cpu().numpy()*.025
                for i,table in enumerate(cal['tables']):
                    grid=np.asarray(table).T
                    step=np.abs(np.interp(after[:,i],*grid)-np.interp(before[:,i],*grid))
                    assert np.all(step<=rate*.02+.01), (tick,i,float(np.max(step-rate*.02)))
                audits.append(tick)
            return sent
        return command
    rows=compare(args,[0]*len(rates),configure,policy)
    if targets:
        np.savez_compressed(root/(args.out+'_targets.npz'),target=np.asarray(targets),
                            layout=saved_layout[0],seed=args.seed,rates=np.asarray(rates))
    ranking=[]
    for adj,rate,row in zip(adjustments,rates,rows):
        utility=(np.asarray(row['passed'],float)-.35*np.asarray(row['drops'],float)).mean()
        ranking.append(dict(adjustment=np.array(adj).tolist(),cps=None if np.isinf(rate) else rate,
                            objective=float(utility),**row))
        ranking[-1]['hold_ticks']=30
    if curve_ids is not None:
        for item,(i,on) in zip(ranking,pairs):
            item.update(curve=i,projected=on)
    if args.mode in ('train','select'):
        ranking.sort(key=lambda r:r['objective'],reverse=True)
    result=dict(seed=args.seed,n=args.n,steps=args.steps,mode=args.mode,previous=args.previous,
                radius_mm=args.radius_mm,audit_ticks=audits,ranking=ranking)
    (root/(args.out+'.json')).write_text(json.dumps(result,allow_nan=False))
    print([(r['cps'],sum(r['passed']),sum(r['drops'])) for r in ranking],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--steps',type=int,choices=(300,600,1000,3000),required=True)
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--mode',choices=('train','select','validate','limits','curve_screen','curve_validate'),required=True)
    p.add_argument('--previous')
    p.add_argument('--population',type=int,default=14)
    p.add_argument('--out',required=True)
    run(p.parse_args())
