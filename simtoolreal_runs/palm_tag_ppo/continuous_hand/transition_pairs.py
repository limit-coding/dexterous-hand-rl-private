"""Summarize matched policy changes and time to the first failed requirement."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import binomtest
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def analyze(path,out,anchor,reference=None,labels=None):
    spec=json.loads(path.read_text())
    weights=json.loads(anchor.read_text())['weights']
    base=json.loads(reference.read_text())['weights'] if reference else [0.]*len(weights)
    labels=labels or ['原融合','新过渡动作']
    original=next(v for v in spec['ranking'] if v['weights']==base)
    contender=next(v for v in spec['ranking'] if v['weights']==weights)
    center=np.asarray(json.loads((Path(__file__).resolve().parents[3]/'simtoolreal/assets/gmh15/control.json').read_text())['cube_position'])
    n=spec['n']
    with np.load(path.with_name(path.stem+'_trace.npz')) as z:
        layout=z['layout']
        trace=z['pose']
        initial=z['initial_quats'] if 'initial_quats' in z else np.tile([0.,0.,0.,1.],(trace.shape[1],1))
    records=[]
    plt.rcParams.update({'font.family':'PingFang HK','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(9.4,4))
    for k,(hold,axis) in enumerate(zip(spec['holds_ticks'],axes)):
        for v,label,color in [(original,labels[0],'#596579'),(contender,labels[1],'#007e76')]:
            row=v['rows'][k]
            p=trace[:,layout[k,v['lane_group']]]
            rot=Rotation.from_quat(np.concatenate((initial[layout[k,v['lane_group']]][None],p[:,:,3:])).reshape(-1,4))
            dx=(rot[n:]*rot[:-n].inv()).as_rotvec().reshape(3000,n,3)[:,:,0]
            cum=np.vstack((np.zeros(n),dx.cumsum(0)))/(2*np.pi)
            bad=(np.linalg.norm(p[:,:,:3]-center,axis=2)>.11)|(p[:,:,2]<.18)|~np.isfinite(p).all(2)
            bad[99:] |= (cum[100:]-cum[:-100])*360 < 15
            bad[-1] |= (cum[-1]<6)|(cum[-1]-cum[-501]<1)
            remaining=~np.maximum.accumulate(bad,axis=0)
            np.testing.assert_array_equal(remaining[-1],row['passed'])
            curve=np.r_[100.,remaining.mean(1)*100]
            ts=np.arange(len(curve))*.02
            axis.step(ts,curve,where='post',lw=2,label=label,color=color)
            records.append(dict(hold_s=hold*.02,policy=label,still_eligible_at_5s=int(remaining[249].sum()),
                                still_eligible_at_10s=int(remaining[499].sum()),passes=sum(row['passed']),drops=sum(row['drops'])))
        x=np.asarray(original['rows'][k]['passed'])
        y=np.asarray(contender['rows'][k]['passed'])
        delta=y.astype(int)-x
        boot=np.random.default_rng(1951).choice(delta,(10000,n),replace=True).mean(1)
        rescued,lost=int((~x&y).sum()),int((x&~y).sum())
        records[-1].update(rescued=rescued,lost=lost,paired_difference_ci=np.quantile(boot,[.025,.975]).tolist(),
                           paired_p=binomtest(rescued,rescued+lost).pvalue if rescued+lost else 1.)
        axis.set(title='立即拨动' if hold==0 else '保持抓姿 0.60 秒后拨动',xlabel='从复位起的仿真时间（秒）',xlim=(0,60),ylim=(0,102))
        axis.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('仍满足连续拨动要求的起点（%）')
    axes[0].legend(frameon=False,loc='lower left')
    fig.tight_layout()
    fig.savefig(out.with_suffix('.png'),dpi=170)
    out.with_suffix('.json').write_text(json.dumps(dict(seed=spec['seed'],n=n,radius_mm=spec['radius_mm'],rows=records),indent=2,ensure_ascii=False))
    print(records)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('anchor',type=Path)
    p.add_argument('--reference',type=Path)
    p.add_argument('--labels',nargs=2)
    a=p.parse_args()
    analyze(a.path,a.out,a.anchor,a.reference,a.labels)
