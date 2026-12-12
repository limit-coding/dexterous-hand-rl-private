"""Assess the incremental tactile signal at matched per-trial calibration false-alarm budgets."""
import argparse
import json
from pathlib import Path

import numpy as np
from fit_steady_stall import dataset, performance, sustained, train
from material_results import compare


def audit(training, test, fusion_spec, output):
    tr, te = dataset(training), dataset(test)
    spec = json.loads(fusion_spec.read_text())
    assert (tr['seed'],te['seed']) == (spec['train_seed'],spec['test_seed'])
    ids = np.random.default_rng(397105).permutation(len(tr['passed']))
    fit, cal = np.split(ids,[round(len(ids)*.7)])
    clean_cal = cal[tr['passed'][cal]]
    check_ids = np.arange(len(te['passed']))
    outputs = {}
    flags = {}
    for name in ('encoder','fusion'):
        if name=='encoder':
            # The first five feature blocks each contain seven proprioceptive channels.
            u,v = (dict(d, x=d['x'][:,:,:35]) for d in (tr,te))
            m = train(u,fit)
            peaks = np.sort(sustained(u,m,clean_cal).max(0))
            m['threshold'] = float(peaks[int(np.ceil(.95*len(peaks)))-1])
        else:
            u,v = tr,te
            m = spec['model']
        out = performance(v,m,check_ids)
        alerts = (sustained(v,m,check_ids)>m['threshold']) & v['valid']
        y = v['y']
        flags[name] = ((alerts & y).any(0)[y.any(0)],alerts[:,v['passed']].any(0))
        first = alerts.argmax(0)
        out['first_alert_overlaps_stall'] = int((alerts.any(0)&y[first,check_ids]).sum())
        outputs[name] = out
    rng = np.random.default_rng(42962)
    effects = {k:compare(flags['encoder'][i],flags['fusion'][i],rng)
               for i,k in enumerate(('stall_detected','false_alert_in_full_success'))}
    result = dict(train_seed=tr['seed'],test_seed=te['seed'],summary=outputs,paired=effects)
    output.write_text(json.dumps(result,indent=2))
    print(outputs,effects)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    for k in ('training','test','model','output'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    audit(a.training,a.test,a.model,a.output)
