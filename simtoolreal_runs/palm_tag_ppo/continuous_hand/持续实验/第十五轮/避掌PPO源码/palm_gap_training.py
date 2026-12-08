"""Fit finger posture against a conservative, per-frame geometric success score."""
import argparse
import itertools
import json

from common import here,np,torch
from palm_contact_test import configure
from train_grasp_transition import GraspTransition


def rotation_columns(q):
    x,y,z,w=q.unbind(1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                        2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                        2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),dim=1).reshape(-1,3,3)


class GapStudy:
    def __init__(self,args):
        self.args=args
        base=[0.]*4
        if args.mode=='fit':
            rng=np.random.default_rng(np.random.SeedSequence([args.seed,923]))
            count=15
            grid=np.column_stack([(rng.permutation(count)+rng.random(count))/count for _ in base])
            self.options=[base]+((2*grid-1)*[.045,.045,.07,.03]).tolist()
        else:
            prior=json.loads((here/'run'/(args.previous+'.json')).read_text())
            assert prior['seed']!=args.seed
            ranked=sorted(prior['candidates'][1:],key=lambda v:v['worst_utility'],reverse=True)
            self.options=[base]+[v['setting'] for v in ranked[:(4 if args.mode=='select' else 1)]]
        self.arms=list(itertools.product(range(len(self.options)),('original','palm_cube_pair_disabled')))
        self.names=[f'candidate_{i}_{c}' for i,c in self.arms]
        self.video_name=self.names[-1]

    def configure(self,sim,layout):
        configure(sim,layout,[c for _,c in self.arms])
        planes=json.loads((here/'run/palm_fixed_planes12.json').read_text())
        np.testing.assert_allclose(planes['half_size_m'],.027)
        device=sim.motor_targets.device
        self.layout=layout
        banks=[np.array(p['normals'],np.float32) for p in planes['parts']]
        support=np.concatenate([p['support'] for p in planes['parts']])
        normals=torch.tensor(np.concatenate(banks),device=device)
        levels=torch.tensor(support,dtype=torch.float32,device=device)
        self.lower=torch.full((layout.size,),float('inf'),device=device)
        self.frames=0
        post=sim.post_physics_step
        def observe():
            post()
            root=sim.root_states[:,1]
            q=torch.nn.functional.normalize(root[:,3:7],dim=1)
            matrix=rotation_columns(q)
            radii=.027*torch.matmul(normals,matrix).abs().sum(2)
            gaps=root[:,:3]@normals.T-levels-radii
            a,b=gaps.split([len(x) for x in banks],dim=1)
            lower=torch.minimum(a.amax(1),b.amax(1))
            self.lower=torch.minimum(self.lower,lower)
            self.frames+=1
        sim.post_physics_step=observe

    def controller(self,params,device,weights,layout,entry):
        params[:,7]+=entry[0]
        params[:,8]+=entry[1]
        for (i,_),ids in zip(self.arms,layout):
            thumb,ring,phase,support=self.options[i]
            params[ids,3]+=thumb
            params[ids,2]+=ring
            params[ids,5]+=phase
            params[ids,4]+=support
        return GraspTransition(params,device,weights)

    def summarize(self,result):
        assert self.frames==result['steps']
        lower=self.lower.cpu().numpy()*1000
        assert np.isfinite(lower).all()
        result.update(mode=self.args.mode,previous=self.args.previous,candidates=[])
        for i,setting in enumerate(self.options):
            scores=[]
            for arm in (2*i,2*i+1):
                row=result['rows'][arm]
                passed=np.array(row['passed'])
                g=lower[self.layout[arm]]
                certified=passed&(g>1.01)
                utility=np.mean(certified)-.35*np.mean(row['drops'])+.03*np.mean(passed)
                row.update(setting=setting,contact=self.arms[arm][1],minimum_plane_mm=g.tolist(),
                           certified=certified.tolist())
                scores.append(float(utility))
            result['candidates'].append(dict(setting=setting,utility=scores,worst_utility=min(scores)))


if __name__=='__main__':
    from bus_feedback_trial import run
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['fit','select','validate'],required=True)
    p.add_argument('--previous')
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--out',required=True)
    args=p.parse_args()
    run(args,experiment=GapStudy(args))
