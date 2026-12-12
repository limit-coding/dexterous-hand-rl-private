"""Seven motor channels in anatomical order: four finger flexions followed by the three thumb motors."""
import math
import torch

def contact_channels(x, coupled):
    f=[1,2,3,4,0,0,0]
    force=x[:,14:19][:,f]/math.log(21.)
    change=x[:,26:31][:,f]/math.log(21.)
    if coupled:
        error=((x[:,7:14]-x[:,:7])*4).clamp(-1,1)
        motion=(x[:,19:26]*4).clamp(-1,1)
        return torch.cat((force*error,force*motion),dim=1)
    return torch.cat((force,change),dim=1)
