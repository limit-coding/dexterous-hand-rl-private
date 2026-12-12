"""Perturb only the mounting-frame calibration of the five tactile sensors, at fixed pad friction."""
import argparse
import math
from common import np,torch
from directional import DirectionExperiment
from surface_bus import run

NAMES=['pad50_magnitude','pad50_direction','pad50_plus15','pad50_minus15']
ANGLES=(0,0,15,-15)
AXES=(0,1,2,0,1)


class FrameTrial(DirectionExperiment):
    def __init__(self,args):
        super().__init__(args)
        self.branches=['magnitude','direction','direction','direction']
        self.candidates=list(range(4))
        self.groups=[(i,0,.5) for i in self.candidates]
        self.arms=[(i,'scan') for i in self.candidates]
        self.settings=[(1,.25,1.5)]*4
        self.names=NAMES
        self.video_name=NAMES[1]
        args.fixture_xyz_mm=[self.placement]*4
        args.coefficients=[(.1,.5,.8)]*4

    def configure(self,sim,layout):
        super().configure(sim,layout)
        self.frame=[]
        self.per_arm={}
        for ids,deg in zip(layout,ANGLES):
            c,s=math.cos(math.radians(deg)),math.sin(math.radians(deg))
            rotation=np.tile(np.eye(3),(5,1,1))
            for i,axis in enumerate(AXES):
                a,b=(axis+1)%3,(axis+2)%3
                rotation[i,a,a]=rotation[i,b,b]=c
                rotation[i,a,b],rotation[i,b,a]=-s,s
            np.testing.assert_allclose(rotation@rotation.transpose(0,2,1),np.tile(np.eye(3),(5,1,1)),atol=1.e-7)
            self.frame.append(torch.as_tensor(rotation,device=self.history.device,dtype=torch.float32))
            self.per_arm[int(ids[0])]=len(self.frame)-1
        self.transform_error=torch.zeros_like(self.error)
        self.change=[torch.zeros_like(self.error) for _ in ANGLES]

    def inputs(self,x,ids,variant):
        combined=super().inputs(x,ids,variant)
        # The index groups are fixed before evaluation. Do not introduce an extra GPU sync on each action.
        k=self.arm_by_object[id(ids)]
        if ANGLES[k]==0:
            return combined
        v=combined[:,37:].reshape(-1,5,3)
        rotated=torch.einsum('fij,nfj->nfi',self.frame[k],v)
        self.transform_error=torch.maximum(self.transform_error,(v.norm(dim=2)-rotated.norm(dim=2)).abs().max())
        self.change[k]=torch.maximum(self.change[k],(rotated-v).abs().max())
        return torch.cat((x,rotated.flatten(1)),dim=1)

    def controller(self,*args):
        control=super().controller(*args)
        self.arm_by_object={id(actor.ids):self.per_arm[int(actor.ids[0])] for actor in control.models.values()}
        assert set(self.arm_by_object.values())==set(range(4))
        return control

    def summarize(self,report):
        super().summarize(report)
        changes=[x.item() for x in self.change]
        assert changes[:2]==[0.,0.] and min(changes[2:])>0 and self.transform_error.item()<1.e-5
        assert len({r['source']['sha256'] for r in report['rows'][1:]})==1
        report.update(degrees=list(ANGLES),finger_rotation_axes=list(AXES),max_component_changes=changes,
                      max_magnitude_change=self.transform_error.item())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('seed','n','steps','final-iteration'):
        p.add_argument('--'+key,type=int,required=True)
    p.add_argument('--prefix',required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.mode,a.branch,a.iteration,a.radius_mm='validate','compare',0,.5
    run(a,experiment=FrameTrial(a))
