"""Reward early clearance in the handoff interval identified on independent successful trials."""
import argparse
import copy
import json
from common import here,np,torch
from late_training import LatePPO,WARM,candidate
from palm_gap_training import rotation_columns
from spawn_bus import run

FIRST=210
LAST=500


class GuardPPO(LatePPO):
    def __init__(self,args):
        if args.mode=='validate':
            # Construct the standard three-actor layout; select the two arms using this experiment's score.
            template=copy.copy(args)
            template.mode='select'
            super().__init__(template)
            self.args=args
            self.candidates=[0,1,2]
            self.names=['reference_scan','continued_scan','guard_scan']
            self.models_to_test=[WARM]
            for group,weights in [('continued','fusion_late21_continued'),('guard','fusion_guard23_guard')]:
                it=candidate(self.root,'fusion_guard23_'+group,args.seed)
                self.models_to_test.append(self.root/(weights+'_iter%02d.pt'%it))
            self.video_name=self.names[-1]
            args.fixture_xyz_mm=template.fixture_xyz_mm
            args.setter='spawn'
        else:
            super().__init__(args)

    def configure(self,sim,layout):
        super().configure(sim,layout)
        parts=json.loads((here/'run/palm_fixed_planes12.json').read_text())['parts']
        assert [p['name'] for p in parts]==['right_palm_link','right_index_camera_link_0']
        dev=sim.motor_targets.device
        normals=torch.as_tensor(np.concatenate([p['normals'] for p in parts]),device=dev,dtype=torch.float32)
        support=torch.as_tensor(np.concatenate([p['support'] for p in parts]),device=dev,dtype=torch.float32)
        lengths=[len(p['normals']) for p in parts]
        self.guard_cost=torch.zeros(layout.size,device=dev)
        peak=torch.zeros_like(self.guard_cost)
        pending=torch.zeros_like(peak)
        parent=sim.post_physics_step
        tick=0

        def measure():
            nonlocal tick
            parent()
            tick+=1
            if not (self.fit and self.args.arm=='guard' and FIRST<tick<=LAST):
                return
            state=sim.root_states[:,1]
            orientation=rotation_columns(torch.nn.functional.normalize(state[:,3:7],dim=1))
            radius=.027*(normals@orientation).abs().sum(2)
            planes=(state[:,:3]@normals.T-support-radius).split(lengths,dim=1)
            gap=torch.minimum(planes[0].amax(1),planes[1].amax(1))
            severity=((.004-gap)/.004).clamp(0,1)
            live=self.end<0
            worsening=torch.where(live,(severity-peak).clamp_min(0.),0.)
            peak.add_(worsening)
            pending.add_(3*worsening+.004*torch.where(live,severity,0.))
            if tick%5==0:
                self.trainer.rewards[-1].sub_(pending)
                self.guard_cost.add_(pending)
                pending.zero_()
        sim.post_physics_step=measure

    def summarize(self,result):
        # Apply the original rotation/holding score and update the policy with the additional cost.
        super().summarize(result)
        for rank,row in zip(result['ranking'],result['rows']):
            rank['score']=float(np.mean(row['passed'])+.6*np.mean(row['certified'])-.35*np.mean(row['drops']))
        if self.fit:
            assert self.guard_cost.max().item()>0
        assert self.guard_cost.max().item() <= 3+.004*(LAST-FIRST)+1.e-5
        result.update(arm=self.args.arm,guard_ticks=[FIRST+1,LAST],guard_distance_m=.004,
                      guard_cost_max=self.guard_cost.max().item(),guard_cost_mean=self.guard_cost.mean().item())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('seed','steps','n','iteration'):
        p.add_argument('--'+k,type=int,default=0)
    for k in ('out','prefix','arm','mode'):
        p.add_argument('--'+k,required=True)
    a=p.parse_args()
    assert a.mode in ('fit','select','validate') and a.arm in ('guard','continued','compare')
    assert (a.mode=='fit')==(a.iteration>0) and (a.mode=='validate')==(a.arm=='compare')
    a.variant='continued'  # Both branches use the same underlying LatePPO without the two-second penalty.
    a.radius_mm=.5
    run(a,experiment=GuardPPO(a))
