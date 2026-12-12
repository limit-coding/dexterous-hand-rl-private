from pathlib import Path
import json
import subprocess
import sys
import time
from zipfile import BadZipFile
import numpy as np

folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder/'手部转角估计'))
from estimate import evaluate,fit,write
from vector_estimate import directional_features,read_vectors,KINDS

remote='3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'
fitstem='fusion_vector23_fit'
domain='directional'
options=dict(kinds=KINDS,load_data=read_vectors,feature_builder=directional_features)


def ready(stem):
    return all((folder/(stem+ext)).exists() for ext in ('_past2.npz','_vectors.npz'))


def review():
    subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=8',
                    '--include=fusion_vector23_*.json','--include=fusion_vector23_*_past2.npz','--include=fusion_vector23_*_vectors.npz',
                    '--include=fusion_observer23_?_vectors.npz','--exclude=*',remote,str(folder)+'/'],check=True,timeout=180)
    if not ready(fitstem):
        return
    if not (folder/f'{domain}_估计模型.json').exists():
        fit(folder,domain,source=('fusion_vector23',869342),**options)
    paths=[]
    for label in 'AB':
        path=folder/f'{domain}_materials_{label}_转角误差.json'
        if ready('fusion_observer23_'+label) and not path.exists():
            evaluate(folder,domain,'materials',label,compare_to='vector',baselines=('encoder','fused'),**options)
        paths.append(path)
    if not all(p.exists() for p in paths):
        return
    results=[json.loads(p.read_text()) for p in paths]
    assert [r['seed'] for r in results]==[467392,751863] and results[0]['sha256']==results[1]['sha256']
    rows={}
    for condition in results[0]['conditions']:
        summary={}
        arms=[r['conditions'][condition] for r in results]
        errors={}
        for k in KINDS:
            entries=[a[k] for a in arms]
            errors[k]=[np.asarray(x['per_trial_mae']) for x in entries]
            defined=np.concatenate(errors[k]); defined=defined[defined>=0]
            summary[k]=dict(measurable_trials=len(defined),equal_trial_mae=float(defined.mean()),
                            **{j:sum(e[j] for e in entries) for j in ('trials','valid_windows','slow_windows','detected','false_alerts')})
        diff=[]
        for x,y in zip(errors['fused'],errors['vector']):
            np.testing.assert_array_equal(x>=0,y>=0)
            diff.append((x-y)[x>=0])
        rng=np.random.default_rng(564782)
        means=sum(rng.choice(d,(10000,len(d))).sum(1) for d in diff)/sum(map(len,diff))
        summary['gain_direction_over_magnitude_deg']=dict(mean=float(np.concatenate(diff).mean()),
                ci=np.quantile(means,[.025,.975]).tolist(),by_seed=[float(x.mean()) for x in diff])
        rows[condition]=summary
    write(folder/'三轴触觉增益两批.json',dict(seeds=[r['seed'] for r in results],rows=rows,weights_sha256=results[0]['sha256']))

if __name__=='__main__':
    while not (folder/'三轴触觉增益两批.json').exists():
        try:
            review()
        except (subprocess.SubprocessError,BadZipFile,EOFError,json.JSONDecodeError) as exc:
            print(exc,flush=True)
        time.sleep(50)
