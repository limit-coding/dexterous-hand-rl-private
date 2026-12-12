from common import *
from distill import fit
import argparse

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset')
    p.add_argument('--suffix',default='warm')
    args=p.parse_args()
    torch.manual_seed(727481)
    path=here/'run'
    x,y=(b.cuda().float() for b in torch.load(path/args.dataset))
    models=[SpinHand(t).cuda() for t in (False,True)]
    opts=[torch.optim.AdamW(m.parameters(),lr=.00045) for m in models]
    print('cloning loss',fit(models,opts,x,y,2000),flush=True)
    for m,name in zip(models,['enc','touch']):
        torch.save(m.state_dict(),path/(name+args.suffix+'.pt'))
