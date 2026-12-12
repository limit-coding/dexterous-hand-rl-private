import json
from common import here,np,torch
from pad_risk_recovery import fused_features,assign_blocks

frozen=json.loads((here/'run/fusion_padrisk16_model.json').read_text())
check=next(r for r in frozen['checks'] if r['tick']==60)
m=check['risk']
mean,scale,coef=[torch.tensor(m[k],dtype=torch.float32) for k in ('mean','scale','w')]
for seed,truth in zip(frozen['seeds'][1:],check['tests']):
    stem=f'fusion_padobserver14_{seed}'
    row=json.loads((here/'run'/(stem+'.json')).read_text())['rows'][0]
    with np.load(here/'run'/(stem+'_hand.npz')) as z:
        poses=z['obs']
        # The controller's oldest, middle and newest slots are -10, -5 and 0 ticks.
        h=np.stack([poses[10],poses[11],poses[11],poses[12]],axis=1)
        feat=fused_features(torch.tensor(h))
        risk=torch.sigmoid(((feat-mean)/scale).clamp(-5,5)@coef[1:]+coef[0]).numpy()
        flag=risk>=check['threshold']
        live=z['alive'][12]
    drop=np.array(row['drops'])
    assert (flag&live&drop).sum()==truth['true_alerts'] and (flag&live&~drop).sum()==truth['false_alerts']
    for k in [2,4,9]:
        act,block=assign_blocks(risk,flag,live,k,seed)
        for tag in np.unique(block[block>=0]):
            group=block==tag
            assert group.sum()==k and np.ptp(flag[group].astype(int))==0
            np.testing.assert_array_equal(np.sort(act[group]),np.arange(k))
        assert np.array_equal(act<0,~live)
    print(dict(seed=seed,flagged=int(flag.sum()),true_alerts=int((flag&drop).sum())),flush=True)
