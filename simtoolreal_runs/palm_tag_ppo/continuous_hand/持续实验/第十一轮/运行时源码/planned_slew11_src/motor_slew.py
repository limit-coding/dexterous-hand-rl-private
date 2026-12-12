"""Limit each target increment in calibrated motor counts, keeping tactile and encoder control."""
from common import torch


def interp(x, table, inverse=False):
    a,b=(table[1],table[0]) if inverse else (table[0],table[1])
    x=x.clamp(a[0],a[-1])
    i=torch.searchsorted(a,x.contiguous()).clamp(1,len(a)-1)
    return b[i-1]+(x-a[i-1])*(b[i]-b[i-1])/(a[i]-a[i-1])


class CountLimiter:
    def __init__(self,calibration,rates,device):
        self.tables=[torch.tensor(t,device=device,dtype=torch.float32).T.contiguous() for t in calibration['tables']]
        self.step=torch.as_tensor(rates,device=device,dtype=torch.float32)*.02

    def apply(self,current,act):
        desired=(current+.025*act).clamp(0.,1.)
        # Four long fingers use counts / 10000 directly.
        bound=self.step[:,None]/10000.
        diff=(desired[:,:4]-current[:,:4]).clamp(-bound,bound)
        channels=[diff]
        for i in range(4,7):
            table=self.tables[i]
            old=interp(current[:,i],table)
            want=interp(desired[:,i],table)
            limited=old+(want-old).clamp(-self.step,self.step)
            capped=interp(limited,table,inverse=True)
            unchanged=(want-old).abs()<=self.step
            target=torch.where(unchanged,desired[:,i].clamp(max=table[0,-1]),capped)
            channels.append((target-current[:,i])[:,None])
        output=(torch.cat(channels,dim=1)/.025).clamp(-1.,1.)
        return torch.where(torch.isinf(self.step[:,None]),act,output)
