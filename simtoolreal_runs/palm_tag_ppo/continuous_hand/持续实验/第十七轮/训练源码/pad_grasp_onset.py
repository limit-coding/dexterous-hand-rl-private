"""Compare the information available during the first stroke before the 1.2 s intervention."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from pad_start_prediction import dataset,logistic,probability


def measure(folder):
    files=[folder/f'fusion_padobserver14_{s}.json' for s in (459218,817635,629473)]
    out=[]
    for tick in (30,40,50,60):
        x,_,labels=dataset(files[0],tick)
        model=logistic(x,labels)
        threshold=float(np.quantile(probability(x,model)[~labels],.90))
        tests=[]
        for p in files[1:]:
            x,_,d=dataset(p,tick)
            scores=probability(x,model)
            flag=scores>=threshold
            npos=int(sum(d));nneg=len(d)-npos
            auc=float((rankdata(scores)[d].sum()-npos*(npos+1)/2)/(npos*nneg))
            tests.append(dict(seed=json.loads(p.read_text())['seed'],n=len(d),positives=npos,
                              hits=int((flag&d).sum()),false=int((flag&~d).sum()),auc=auc))
        out.append(dict(tick=tick,threshold=threshold,tests=tests))
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    out=measure(a.data)
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False))
    for row in out:
        print(row['tick'], [(v['hits'],v['false'],round(v['auc'],3)) for v in row['tests']])
