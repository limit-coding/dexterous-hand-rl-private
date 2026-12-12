from common import *
from rhythm import Rhythm
from train_feedback import StrokeFeedback
import json
import argparse

class FeedbackGait(Rhythm):
    def __init__(self,params,device):
        super().__init__(params[:,:9],device)
        self.extras=torch.tensor(params[:,9:],dtype=torch.float32,device=device)
        self.model=StrokeFeedback().to(device)
        self.model.load_state_dict(torch.load(here/'run/phase_touch.pt',map_location=device))
        self.model.eval()

    def __call__(self,h):
        w,tracking,tempo,kick=self.extras.T
        ph=self.phase.clone()
        age=torch.full_like(ph,.02*self.t)
        base=self.reference(h)
        pred=self.model(h,ph,age)
        blend=((age-self.p[:,7])/.4).clamp(0,1)
        motor=(h[:,-1,7:14]+1)/2
        measured=(h[:,-1,:7]+1)/2
        # Four-tick target head. Extrapolate the proposed step toward this target;
        # the nominal stroke maintains excitation when observations are ambiguous.
        pred_target=motor+tracking[:,None]*(pred[:,:7]-motor)
        target=torch.lerp(base,pred_target,(blend*w)[:,None])
        target+=kick[:,None]*(motor-measured).clamp(-.06,.06)*blend[:,None]
        self.phase+=blend*.02*tempo*(pred[:,7].clamp(.8,1.9)-self.p[:,0])
        return ((target-motor)/.025).clamp(-1,1)

def build(args):
    prev=json.loads((here/'run'/args.parent).read_text())
    rng=np.random.default_rng(args.seed)
    arr=[]
    for i in range(args.variants):
        p=np.array(prev[i%min(4,len(prev))]['params'])
        if i%5==0:
            p=np.array([1.47,1.,0.,0.,0.,0.,.10,1.7,0.])
        if i<8:
            opt=[.65 if i<4 else .9,.32,.5,0.]
        else:
            opt=[rng.uniform(.25,.99),rng.uniform(.16,.85),rng.uniform(0,1),rng.uniform(-.06,.12)]
        arr.append(np.r_[p,opt].tolist())
    (here/'run'/args.out).write_text(json.dumps(arr))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--parent',required=True);p.add_argument('--out',required=True)
    p.add_argument('--variants',type=int,default=64);p.add_argument('--seed',type=int,default=949127)
    build(p.parse_args())
