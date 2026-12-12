"""Exchange 100% and 110% rate assignments at the same simulator lane IDs and seeds."""
import argparse
from rates import RateTrial
from surface_bus import run

class Cross(RateTrial):
    def __init__(self,args):
        super().__init__(args)
        self.groups=[(mu,{1.:1.1,.9:.9,1.1:1.}[rate]) for mu,rate in self.groups]
        self.names=['pad%d_rate%d'%(round(10*mu),round(100*rate)) for mu,rate in self.groups]

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('seed','n','steps'):
        p.add_argument('--'+k,type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.setter,a.mode,a.radius_mm='spawn','validate',.5
    run(a,experiment=Cross(a))
