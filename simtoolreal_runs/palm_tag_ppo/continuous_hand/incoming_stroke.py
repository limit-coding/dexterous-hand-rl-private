"""Train a small advance of the closing finger during an encoder- and tactile-confirmed handoff."""
import argparse
import itertools
import json

from common import here, torch
from train_grasp_transition import GraspTransition


class IncomingStroke(GraspTransition):
    def __init__(self,params,device,weights,settings):
        super().__init__(params,device,weights)
        self.settings = torch.as_tensor(settings,device=device,dtype=torch.float32)

    def reference(self,history):
        phase = self.phase.clone()
        t = self.t*.02
        nominal = super().reference(history)
        self.nominal = nominal
        desired = nominal.clone()
        amp, lookahead, contact_mode = self.settings.T
        frame = history[:,-1]
        force = frame[:,-5:].expm1()
        step = self.p[:,0]*.02
        thumb_phase = phase+self.p[:,5]
        ring = self.finger_wave(phase,2)
        thumb = self.finger_wave(thumb_phase,5)
        ring_closes = self.finger_wave(phase+step,2)>ring
        thumb_closes = self.finger_wave(thumb_phase+step,5)>thumb
        for motor,active,angle,wave,incoming,outgoing in (
                (2,ring_closes & ~thumb_closes,phase,ring,3,0),
                (5,thumb_closes & ~ring_closes,thumb_phase,thumb,0,3)):
            active = active & (t>=self.p[:,7]+.4)
            available = (self.finger_wave(angle+step*lookahead,motor)-wave)*self.p[:,1]
            advance = torch.minimum(available.clamp(min=0),amp)
            lag = ((frame[:,7+motor]-frame[:,motor])*.5).clamp(min=0)
            room = (1-lag/.09).clamp(0,1)
            load = (force[:,incoming]/.75).clamp(0,1)
            support = (force[:,outgoing]/.50).clamp(0,1)
            feedback = room*support*torch.where(contact_mode>0,load,1-load)
            gate = torch.where(contact_mode==0,torch.ones_like(feedback),feedback)
            desired[:,motor] = (nominal[:,motor]+active*gate*advance).clamp(0,1)
        return desired


def search(args):
    from bus_feedback_trial import run
    baseline = [0.,2.,1.]
    if args.mode=='fit':
        options = [baseline]+[list(v) for v in itertools.product((.015,.035),(2.,5.),(-1.,1.))]
    else:
        prior = json.loads((here/'run'/(args.previous+'.json')).read_text())
        assert prior['seed']!=args.seed
        ranked = sorted(prior['rows'][1:],key=lambda r:r['objective'],reverse=True)
        challengers = [r['support_settings'] for r in ranked]
        if args.mode=='select':
            options = [baseline]+challengers[:4]
        else:
            chosen = challengers[0]
            options = [baseline,[*chosen[:2],0.],chosen]
    run(args,feedback_options=options)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['fit','select','validate'],required=True)
    p.add_argument('--previous')
    p.add_argument('--n',type=int,required=True)
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--radius-mm',type=float,default=.5)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',required=True)
    args=p.parse_args()
    args.incoming_stroke=True
    search(args)
