from pathlib import Path
import json
import argparse
import numpy as np
import torch
from scipy.signal import find_peaks

def fit(data,scores,out):
    x,_=torch.load(data,map_location='cpu',weights_only=True)
    passed=np.asarray(json.loads(Path(scores).read_text())['passed'])
    targets=(x.reshape(-1,len(passed),4,26)[:,:,-1,7:14].float().numpy()+1)/2
    # The teacher wrote the first 125 states at 50 Hz, later every fourth tick.
    q=np.arange(48)/48.
    strokes=[]
    for lane in np.flatnonzero(passed):
        steady=targets[180:,lane]
        peaks=find_peaks(steady[:,2],distance=6,prominence=.15)[0]
        for a,b in zip(peaks[:-1],peaks[1:]):
            if 7<=b-a<=11:
                strokes.append(np.stack([np.interp(a+(b-a)*q,np.arange(a,b+1),v[a:b+1]) for v in steady.T],axis=1))
    template=np.median(strokes,axis=0)
    np.savez(out,gait=template.astype('float32'),start=np.median(targets[:125,passed],axis=1).astype('float32'))
    print('strokes',len(strokes),'range',np.ptp(template,axis=0))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['data','scores','out']:p.add_argument(k)
    args=p.parse_args()
    fit(args.data,args.scores,args.out)
