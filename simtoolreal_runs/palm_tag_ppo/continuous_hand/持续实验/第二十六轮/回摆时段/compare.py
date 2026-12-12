from pathlib import Path
import json
import numpy as np

folder=Path(__file__).resolve().parent.parent
def batch(label):
    data=json.loads((folder/f'fusion_rate23_{label}_phasebins.json').read_text())
    check=json.loads((folder.parent/'第二十五轮'/f'fusion_rate23_{label}_strokes.json').read_text())
    assert data['trials']==check['trials'] and data['seed']==check['seed']
    assert [r['rate'] for r in data['rows']]==[1.,1.1]
    per_bin=[]
    for row,name in zip(data['rows'],['pad5_rate100','pad5_rate110']):
        reverse=np.array(row['reverse_deg'])
        np.testing.assert_allclose(reverse.sum(axis=1)/(6*47.6),[b['reverse'] for b in check['arms'][name]])
        # Mean reverse degrees per 100 ms of exposure; equal weighting for each original start.
        per_bin.append(reverse/np.array(row['frames']))
    return np.stack(per_bin,axis=1)

first=batch('A')
delta=first[:,1]-first[:,0]
selected=int(np.argmax(delta.mean(0)))
choice=dict(selection_seed=591826,bin=selected,bounds=[selected/8,(selected+1)/8],mean_extra_deg=delta.mean(0).tolist())
(folder/'回摆相位选择.json').write_text(json.dumps(choice,indent=2))
second=batch('B')
rng=np.random.default_rng(635421)
def summarize(v):
    diff=v[:,1]-v[:,0]
    primary=diff[:,selected]
    # Test specificity separately from whether acceleration worsens the chosen region.
    specificity=primary-np.delete(diff,selected,axis=1).mean(1)
    ids=rng.integers(len(v),size=(16000,len(v)))
    return dict(trials=len(v),mean_reverse_deg_per_100ms=v.mean(0).tolist(),extra_per_bin=diff.mean(0).tolist(),
        selected_delta=float(primary.mean()),ci=np.quantile(primary[ids].mean(1),[.025,.975]).tolist(),
        selected_minus_other_delta=float(specificity.mean()),specificity_ci=np.quantile(specificity[ids].mean(1),[.025,.975]).tolist(),
        highest_observed_bin=int(np.argmax(diff.mean(0))))
out=dict(frozen=choice,A=summarize(first),B=summarize(second))
(folder/'回摆相位独立复验.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out['B']))
