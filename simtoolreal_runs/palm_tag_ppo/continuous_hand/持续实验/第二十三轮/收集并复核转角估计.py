from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time
from zipfile import BadZipFile
import numpy as np

folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder/'手部转角估计'))
from estimate import KINDS,MODES,TESTS,evaluate,fit,write

remote={'nominal':'a800:/fs/fast/u2024000985/Tao/dextrous/gmh15_cube/spin_hand_60/palm_tag_ppo/continuous_hand/run/',
        'materials':'3090:simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand/run/'}


def pull(domain):
    prefix=MODES[domain][0]
    patterns=[prefix+'_*_past2.npz']
    if domain=='materials':
        patterns.extend(prefix+'_'+s+'.json' for s in ('smoke','fit','A','B'))
    subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=8',
                    *['--include='+p for p in patterns],'--exclude=*',remote[domain],str(folder)+'/'],
                   check=True,timeout=160)


def pooled(train,test):
    results=[json.loads((folder/f'{train}_{test}_{label}_转角误差.json').read_text()) for label in 'AB']
    assert [r['seed'] for r in results]==list(TESTS[test])
    assert results[0]['sha256']==results[1]['sha256']
    by_arm={}
    for key in results[0]['conditions']:
        rs=[r['conditions'][key] for r in results]
        output={}
        for kind in KINDS:
            lanes=[np.array(r[kind]['per_trial_mae']) for r in rs]
            total=np.concatenate(lanes)
            total=total[total>=0]
            output[kind]=dict(mae_deg=float(total.mean()),measurable_trials=int(len(total)),
                **{metric:sum(r[kind][metric] for r in rs)
                   for metric in ('trials','valid_windows','slow_windows','detected','false_alerts')})
        rng=np.random.default_rng(783195)
        matched=[]
        for r in rs:
            enc=np.asarray(r['encoder']['per_trial_mae'])
            fused=np.asarray(r['fused']['per_trial_mae'])
            np.testing.assert_array_equal(enc>=0,fused>=0)
            matched.append((enc-fused)[enc>=0])
        draws=sum(rng.choice(v,(12000,len(v))).sum(1) for v in matched)/sum(map(len,matched))
        output['paired_gain_over_encoder_deg']=dict(mean=float(np.concatenate(matched).mean()),
                    by_seed=[v.mean() for v in matched],ci=np.quantile(draws,[.025,.975]).tolist())
        by_arm[key]=output
    write(folder/f'{train}_{test}_两批估计结果.json',dict(seeds=TESTS[test],weights_sha256=results[0]['sha256'],rows=by_arm))


def review():
    for domain,(prefix,_) in MODES.items():
        if (folder/f'{prefix}_fit_past2.npz').exists() and not (folder/f'{domain}_估计模型.json').exists():
            fit(folder,domain)
    for train in MODES:
        if not (folder/f'{train}_估计模型.json').exists():
            continue
        for test,(prefix,_) in MODES.items():
            for label in 'AB':
                output=folder/f'{train}_{test}_{label}_转角误差.json'
                if (folder/f'{prefix}_{label}_past2.npz').exists() and not output.exists():
                    evaluate(folder,train,test,label)
            pooled_file=folder/f'{train}_{test}_两批估计结果.json'
            if not pooled_file.exists() and all((folder/f'{train}_{test}_{key}_转角误差.json').exists() for key in 'AB'):
                pooled(train,test)


if __name__=='__main__':
    while True:
        for d in MODES:
            try:
                pull(d)
            except subprocess.SubprocessError as exc:
                print(exc,flush=True)
        try:
            review()
        except (EOFError,BadZipFile,json.JSONDecodeError) as exc:
            print(exc,flush=True)
        if all((folder/f'{train}_{test}_两批估计结果.json').exists() for train in MODES for test in MODES):
            break
        time.sleep(45)
