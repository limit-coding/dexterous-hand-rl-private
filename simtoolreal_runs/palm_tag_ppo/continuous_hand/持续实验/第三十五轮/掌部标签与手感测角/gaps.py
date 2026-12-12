"""Longest observed consecutive unread run per start during the 4.2-to-10-s handoff; observation ends on drop."""
import json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent

def lengths(valid):
    padded=np.r_[False,~valid,False].astype(np.int8)
    switches=np.diff(padded)
    return np.nonzero(switches==-1)[0]-np.nonzero(switches==1)[0]

def measure(folder):
    samples=[]
    for lab in 'AB':
        with np.load(folder/(lab+'_标签测量.npz')) as v:
            mask=v['alive']&(v['ticks'][:,None]>=210)
            good=np.isfinite(v['measured'][:,:,0])
        per_trial=[]
        for j in range(mask.shape[1]):
            data=good[:,j][mask[:,j]]
            if len(data):
                gaps=lengths(data)
                per_trial.append(dict(trial=j,frames=len(data),fixes=int(data.sum()),longest_frames=int(gaps.max(initial=0))))
        samples.append(per_trial)
    lens=np.asarray([row['longest_frames'] for b in samples for row in b])*.1
    return dict(by_trial=samples,eligible=len(lens),longest_observed_gap_median_p90_s=np.quantile(lens,[.5,.9]).tolist(),
                no_fix_starts=sum(row['fixes']==0 for b in samples for row in b),at_least_one_second=int((lens>=1).sum()),
                at_least_two_seconds=int((lens>=2).sum()))
if __name__=='__main__':
    result={}
    for name,folder in [('36mm',here),('24mm',here/'24毫米标签'),('low36',here/'低清成像_36mm'),('low24',here/'低清成像_24mm')]:
        if all((folder/(l+'_标签测量.npz')).exists() for l in 'AB'):result[name]=measure(folder)
    (here/'换指最长连续丢标.json').write_text(json.dumps(result,indent=2))
    for key,v in result.items():print(key,{k:s for k,s in v.items() if k!='by_trial'})
