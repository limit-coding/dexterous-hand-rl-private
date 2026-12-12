"""At real policy ticks predict whether an upcoming 100 ms window reverses by >1 degree or ends."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial.transform import Rotation

folder=Path(__file__).resolve().parent.parent
source=folder.parent/'第二十三轮'
sys.path.insert(0,str(source/'手部转角估计'))
from vector_estimate import read_vectors
from estimate import write

kinds=['phase','encoder','magnitude','direction']

def load(label,lead):
    stem='fusion_vector23_fit' if label=='fit' else 'fusion_observer23_'+label
    r=json.loads((source/(stem+'.json')).read_text())
    z=read_vectors(source/(stem+'_past2.npz'))
    trace=(folder if label=='fit' else folder.parent/'第二十四轮')/(stem+'_trace.npz')
    with np.load(trace) as tr:
        np.testing.assert_array_equal(tr['pose_ticks'],np.arange(1,3001))
        layout=tr['layout']
        pose=tr['pose']
    assert r['seed']==int(z['seed'])=={'fit':869342,'A':467392,'B':751863}[label]
    n=r['n']
    out={}
    for arm_i,(row,lanes) in enumerate(zip(r['rows'],layout)):
        if row['condition']!='pad5_tuned':
            continue
        assert not any(row['invalid']) and row['pad_mu']==.5
        drop=np.array(row['first_drop_tick'])
        times=z['ticks']
        slices=slice(arm_i*n,(arm_i+1)*n)
        x=z['x'][:,slices]
        v=z['vector'][:,slices].reshape(len(times),n,15)
        # The observed oscillator input is available at the decision, and the nominal future increment is fixed.
        phase=(np.arctan2(x[:,:,31],x[:,:,32])/(2*np.pi))%1
        phase_mid=(phase+(lead+2)*.02*np.float32(1.5441572666168213))%1
        use=(times[:,None]>=620)&(times[:,None]<=2995-lead)&(phase_mid<.125)&((drop<0)|(drop>times[:,None]))
        ti,li=np.nonzero(use)
        tick=times[ti]
        future=np.empty(len(ti))
        for i,lane in enumerate(lanes):
            poseq=Rotation.from_quat(np.vstack(([0.,0.,0.,1.],pose[:,lane,3:])))
            delta=(poseq[1:]*poseq[:-1].inv()).as_rotvec()[:,0]
            if drop[i]<0:
                np.testing.assert_allclose(delta.sum()/(2*np.pi),row['turns'][i],atol=.002)
            cum=np.r_[0.,np.rad2deg(delta).cumsum()]
            positions=li==i
            t=tick[positions]
            future[positions]=cum[t+lead+5]-cum[t+lead]
        lost=(drop[li]>tick)&(drop[li]<=tick+lead+5)
        events=(future < -1.)|lost
        baseline=np.column_stack([phase_mid[ti,li],phase_mid[ti,li]**2,np.minimum(1.,(tick-620)/600)])
        xi=list(range(14))+list(range(19,26))+list(range(34,37))
        sense=list(range(14,19))+list(range(26,31))
        def history(raw):
            current=raw[ti,li]
            recent=(raw[ti-1,li]+raw[ti-2,li]+raw[ti-3,li])/3
            return np.column_stack([current,recent])
        inputs={'phase':baseline}
        inputs['encoder']=np.column_stack([baseline,history(x[:,:,xi])])
        inputs['magnitude']=np.column_stack([inputs['encoder'],history(x[:,:,sense])])
        inputs['direction']=np.column_stack([inputs['magnitude'],history(v)])
        out=dict(inputs=inputs,events=events.astype(float),lanes=li,n=n,seed=r['seed'],ends=int(lost.sum()))
    return out


def weights(lanes):
    return 1./np.bincount(lanes)[lanes]


def fit(d):
    n=d['n']
    held=np.random.default_rng(716429).permutation(n)[:n//4]
    cal=np.isin(d['lanes'],held)
    train=~cal
    y=d['events']
    out={}
    for kind,raw in d['inputs'].items():
        w=weights(d['lanes'][train])
        w*=len(w)/w.sum()
        mu=np.average(raw[train],axis=0,weights=w)
        scale=np.maximum(.01,np.average((raw[train]-mu)**2,axis=0,weights=w)**.5)
        x=np.clip((raw-mu)/scale,-5,5)
        xt=x[train]
        yt=y[train]
        cw=weights(d['lanes'][cal])
        best=None
        for lam in [3.,30.,300.]:
            def loss(beta):
                h=xt@beta[1:]+beta[0]
                err=w*(expit(h)-yt)
                return (w@(np.logaddexp(0,h)-yt*h)+lam/2*np.dot(beta[1:],beta[1:]),
                        np.r_[err.sum(),xt.T@err+lam*beta[1:]])
            r=minimize(loss,np.zeros(x.shape[1]+1),jac=True,method='L-BFGS-B',options={'maxiter':1000})
            assert r.success,r.message
            pred=expit(x[cal]@r.x[1:]+r.x[0])
            brier=np.average((pred-y[cal])**2,weights=cw)
            if best is None or brier<best[0]:
                best=(brier,lam,r.x,pred)
        brier,lam,beta,pred=best
        order=np.argsort(pred)
        threshold=pred[order][np.searchsorted(np.cumsum(cw[order]),.75*cw.sum())]
        out[kind]=dict(mean=mu.tolist(),scale=scale.tolist(),coef=beta.tolist(),threshold=float(threshold),
                       lam=lam,cal_brier=float(brier))
    return dict(training=d['seed'],cal_ids=held.tolist(),models=out)


def test(d,model):
    rows={}
    y=d['events']
    lanes=d['lanes']
    for kind,x in d['inputs'].items():
        m=model['models'][kind]
        z=np.clip((x-m['mean'])/m['scale'],-5,5)
        prob=expit(z@m['coef'][1:]+m['coef'][0])
        alarm=prob>=m['threshold']
        values=[]
        for i in np.unique(lanes):
            ix=lanes==i
            values.append(float(((y[ix]-prob[ix])**2).mean()))
        rows[kind]=dict(mean_brier=float(np.mean(values)),per_trial=values,
                        alerts=int(alarm.sum()),true_alerts=int(y[alarm].sum()))
    return dict(seed=d['seed'],original_starts=d['n'],observed_starts=len(np.unique(lanes)),decisions=len(y),
                ends=d['ends'],events=int(y.sum()),rows=rows)


if __name__=='__main__':
    lead=int(sys.argv[1]) if len(sys.argv)>1 else 0
    assert lead in (0,5)
    tag='提前100毫秒' if lead else ''
    model=fit(load('fit',lead))
    model['lead_ticks']=lead
    path=folder/(tag+'回摆预警冻结模型.json')
    write(path,model)
    evaluated=[test(load(k,lead),model) for k in 'AB']
    results={}
    for kind in kinds:
        a=[q['rows'][kind] for q in evaluated]
        results[kind]=dict(mean_brier=float(np.mean(np.concatenate([r['per_trial'] for r in a]))),
                           alerts=sum(r['alerts'] for r in a),true_alerts=sum(r['true_alerts'] for r in a))
    rng=np.random.default_rng(417582)
    deltas={}
    for a,b in [('phase','encoder'),('encoder','magnitude'),('magnitude','direction')]:
        diffs=[np.subtract(q['rows'][a]['per_trial'],q['rows'][b]['per_trial']) for q in evaluated]
        draw=sum(rng.choice(v,(12000,len(v))).sum(1) for v in diffs)/sum(map(len,diffs))
        deltas[b]=dict(reference=a,mean=float(np.concatenate(diffs).mean()),ci=np.quantile(draw,[.025,.975]).tolist())
    write(folder/(tag+'回摆预警两批.json'),dict(weights_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),seeds=evaluated,
                                       metrics=results,paired_brier_gain=deltas))
    print(results,deltas)
