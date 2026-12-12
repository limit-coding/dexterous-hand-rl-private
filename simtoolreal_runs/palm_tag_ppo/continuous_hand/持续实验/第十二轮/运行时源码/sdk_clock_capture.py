"""Extract the longest uninterrupted command burst and its encoder replies from a held-out SDK log."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def capture(path):
    raw=path.read_bytes()
    rows=[s.split() for s in raw.decode().splitlines()]
    requests=[float(t) for t,d,s in rows if d=='>' and s.startswith('7910225000070e')]
    bursts=np.split(requests,np.flatnonzero(np.diff(requests)>.5)+1)
    writes=max(bursts,key=len)
    assert sum(len(b)==len(writes) for b in bursts)==1 and len(writes)>60
    frames=[]
    ack=[]
    pending=None
    for (t,d,req),(rt,rd,resp) in zip(rows[:-1],rows[1:]):
        if d!='>' or rd!='<':
            continue
        t,rt=float(t),float(rt)
        if not writes[0]<=t<=writes[-1]:
            continue
        if req.startswith('7910225000070e'):
            assert resp.startswith('791022500007') and len(bytes.fromhex(resp))==8
            ack.append(t)
        if req.startswith('790312500007'):
            assert resp.startswith('79030e') and len(bytes.fromhex(resp))==19
            pending=rt
        if req.startswith('79032f100008'):
            assert resp.startswith('790310') and len(bytes.fromhex(resp))==21
            assert pending is not None and 0<rt-pending<.02
            frames.append((pending,rt))
            pending=None
    np.testing.assert_array_equal(ack,writes)
    frames=np.asarray(frames)
    # Every two active writes bracket exactly one full ordered motor/magnetic pair.
    assert len(frames)==len(writes)-1
    assert np.all(writes[:-1]<frames[:,0]) and np.all(frames[:,1]<writes[1:])
    period=writes[-1]-writes[0]
    return dict(source=path.name,sha256=hashlib.sha256(raw).hexdigest(),cycle_s=period,
                clip_start_s=writes[0],clip_end_s=writes[-1],acknowledged_writes=len(ack),
                write_s=(writes[:-1]-writes[0]).tolist(),sample_s=(frames[:,0]-writes[0]).tolist(),
                available_s=(frames[:,1]-writes[0]).tolist(),read_and_write_hz=len(frames)/period,
                read_after_write_ms=np.quantile((frames[:,1]-writes[:-1])*1000,[0,.5,1]).tolist())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    data=capture(a.source)
    a.out.write_text(json.dumps(data,indent=2,allow_nan=False))
    print(data['cycle_s'],data['read_and_write_hz'],data['read_after_write_ms'])
