"""Soften only the periodic finger reference after the opening, retaining fused feedback."""
import argparse
import json
from common import here, np, torch
from matched_handoff import compare
from train_grasp_transition import GraspTransition


def smooth_table(wave,sigma,restore_range):
    if sigma==0:
        return wave.clone()
    bins=len(wave)
    idx=torch.arange(bins,device=wave.device)
    dist=torch.minimum(idx,bins-idx).to(wave.dtype)
    kern=torch.exp(-.5*(dist/(bins*sigma)).square())
    kern/=kern.sum()
    result=(wave[(idx[:,None]-idx[None,:])%bins]*kern[None,:,None]).sum(1)
    if restore_range:
        center=wave.mean(0)
        gain_up=(wave.amax(0)-center)/(result.amax(0)-center).clamp_min(1.e-7)
        gain_down=(center-wave.amin(0))/(center-result.amin(0)).clamp_min(1.e-7)
        gain=torch.minimum(gain_up,gain_down).clamp(1.,1.25)
        result=center+(result-center)*gain
        assert torch.all(result>=wave.amin(0)-1.e-6) and torch.all(result<=wave.amax(0)+1.e-6)
    torch.testing.assert_close(result.mean(0),wave.mean(0),rtol=1e-5,atol=1.e-6)
    return result


def phase_table(wave,strength):
    if strength==0:
        return wave.clone()
    n=len(wave)
    middle=(np.arange(n)+.5)/n
    def bump(center):
        distance=(middle-center+.5)%1.-.5
        shape=np.exp(-.5*(distance/.08)**2)
        return shape/shape.sum()
    broad=bump(.625)
    narrow=bump(.875)
    rate=1.+strength*(narrow-broad)/broad.max()
    assert rate.min()>0 and abs(rate.sum()-n)<1.e-8
    phase=np.r_[0.,rate.cumsum()[:-1]]
    before=np.floor(phase).astype(int)
    amount=torch.as_tensor(phase-before,device=wave.device,dtype=wave.dtype)[:,None]
    index=torch.as_tensor(before,device=wave.device)
    return torch.lerp(wave[index],wave[(index+1)%n],amount)


def run(args):
    root=here/'run'
    weights=json.loads((root/'entry_library8.json').read_text())['weights'][1]
    settings=[(0.,False),(.025,False),(.05,False),(.08,False)]
    if args.refine:
        settings=[(0.,False),(.065,False),(.065,True),(.08,True)]
    if args.warp:
        settings=[(0.,False),(.18,False),(.33,False)]
    if args.frozen is not None:
        settings=[(0.,False),(args.frozen,args.restore_range)]
    assert len(set(settings))==len(settings)

    def setup(params,device,layout):
        order=torch.as_tensor(layout,device=device)
        controllers=[]
        for lanes,(sigma,restore) in zip(layout,settings):
            ctrl=GraspTransition(params[lanes],device,np.tile(weights,(len(lanes),1)))
            wave=ctrl.wave
            target=phase_table(wave,sigma) if args.warp else smooth_table(wave,sigma,restore)
            controllers.append((ctrl,wave,target))
        tick=0

        def command(h):
            nonlocal tick
            result=torch.zeros((len(h),7),device=device)
            if tick>=30:
                for group,((ctrl,wave,target),(sigma,_)) in enumerate(zip(controllers,settings)):
                    if sigma and 250<=tick<=300:
                        frac=(tick-250)/50
                        ctrl.wave=torch.lerp(wave,target,.5*(1-np.cos(np.pi*frac)))
                    result[order[group]]=ctrl(h[order[group]])
            tick+=1
            return result
        return command

    rows=compare(args,[0]*len(settings),batched_policy=setup,trace_stride=1)
    for (sigma,restore),row in zip(settings,rows):
        row.update(restore_range=restore,hold_ticks=30)
        row['warp_strength' if args.warp else 'sigma_cycle']=sigma
    result=dict(steps=args.steps,n=args.n,seed=args.seed,radius_mm=args.radius_mm,weights=weights,rows=rows)
    (root/(args.out+'.json')).write_text(json.dumps(result,allow_nan=False))
    print([(r.get('sigma_cycle',r.get('warp_strength')),sum(r['passed']),sum(r['drops'])) for r in rows],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--radius-mm',type=float,required=True)
    p.add_argument('--steps',type=int,choices=(1000,3000),required=True)
    p.add_argument('--frozen',type=float)
    p.add_argument('--refine',action='store_true')
    p.add_argument('--warp',action='store_true')
    p.add_argument('--restore-range',action='store_true')
    p.add_argument('--out',required=True)
    run(p.parse_args())
