"""Recover synchronized motor and magnetic encoder read / command write events from USB."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def extract(folder, mode):
    stem = 'comparison-' + mode
    path = folder / (stem+'-usb.txt')
    raw = path.read_bytes()
    lines = [s.split() for s in raw.decode().splitlines() if len(s.split()) == 3]
    writes = np.array([float(t) for t, d, v in lines if d == '>' and v.startswith('7910225000070e')])
    summary = json.loads((folder / (stem+'.usb-summary.json')).read_text())
    n = summary['commands']
    matches = [i for i in range(len(writes)-n+1)
               if abs((n-1)/(writes[i+n-1]-writes[i])-summary['usb_command_hz']) < 1.e-6]
    start, = matches
    wr = writes[start:start+n]
    np.testing.assert_allclose(np.quantile(np.diff(wr)*1000,[.5,.95,1]),
                               summary['usb_intervals_ms_p50_p95_max'], atol=.001)
    reads = []
    pending = None
    for (t, direction, request), (rt, response_dir, response) in zip(lines[:-1], lines[1:]):
        if direction != '>' or response_dir != '<':
            continue
        if request.startswith('790312500007') and response.startswith('79030e'):
            pending = (float(rt), np.frombuffer(bytes.fromhex(response)[3:-2], dtype='>u2').tolist())
        if request.startswith('79032f100008') and response.startswith('790310') and pending is not None:
            at, motors = pending
            fresh = float(rt) - at
            if 0 < fresh < .02:
                magnets = np.frombuffer(bytes.fromhex(response)[3:-2], dtype='>i2').tolist()
                reads.append((at, float(rt), motors, magnets))
            pending = None
    # Check the register interpretation against the SDK's logged seven-motor and eight-encoder values.
    archive = folder / (stem+'.jsonl')
    observed = [json.loads(s) for s in archive.read_text().splitlines()]
    matched = checked = 0
    for row in observed:
        t = row['host_monotonic']
        if not wr[0] <= t <= wr[-1]:
            continue
        hand = row['hand']
        checked += 1
        matched += any(abs(t-at) < .5 and hand['motor_positions'] == motors and
                       hand['magnetic_encoders'] == magnets for _,at,motors,magnets in reads)
    assert checked > 100 and matched/checked > .98, (mode, matched, checked)
    # The final write is the first boundary of the next repeated cycle.
    pairs = np.array([(sample, available) for sample, available, _, _ in reads
                      if wr[0] <= sample <= available < wr[-1]]) - wr[0]
    return dict(cycle_s=wr[-1]-wr[0], write_s=(wr[:-1]-wr[0]).tolist(),
                sample_s=pairs[:,0].tolist(), available_s=pairs[:,1].tolist(),
                sdk_frames_matched=matched, sdk_frames_checked=checked, usb_sha256=hashlib.sha256(raw).hexdigest(),
                sdk_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                write_hz=summary['usb_command_hz'], paired_read_hz=len(pairs)/(wr[-1]-wr[0]))


def clocks(trace, phases, steps):
    """Quantize delivery to the next physics tick and retain actual event order at each write."""
    period = trace['cycle_s']
    phase = np.asarray(phases)*period
    now = np.arange(steps)*.02
    # Extend the trace into the previous cycle for causal last-update lookup at the start.
    loops = np.arange(-1, int(np.ceil((now[-1]+period)/period))+2)[:,None]*period
    sample = (loops+trace['sample_s']).ravel()
    available = (loops+trace['available_s']).ravel()
    writes = (loops+trace['write_s']).ravel()
    assert (np.diff(available)>0).all() and (np.diff(writes)>0).all()
    at = now[:,None]+phase
    def encoder_tick(query):
        idx = np.searchsorted(available, query, side='right') - 1
        return np.maximum(0, np.floor((sample[idx]-phase)/.02+1.e-9).astype(np.int32))
    reads = encoder_tick(at)
    end = np.searchsorted(writes, at, side='right')
    begin = np.vstack([end[:1],end[:-1]])
    due = end-begin
    events = []
    for slot in range(int(due.max())):
        i = begin+slot
        enabled = slot < due
        dt = np.where(enabled, writes[i]-writes[i-1], 0.)
        read_at_send = np.where(enabled, encoder_tick(writes[i]), reads)
        events.append((dt.astype(np.float32),read_at_send))
        assert np.all(read_at_send <= np.arange(steps)[:,None])
    assert np.all(reads <= np.arange(steps)[:,None]) and np.all(np.diff(reads,axis=0)>=0)
    return reads, events


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    args = p.parse_args()
    data = {mode:extract(args.folder,mode) for mode in ('optimized','original')}
    for name, trace in data.items():
        read, slots = clocks(trace,np.linspace(0,.99,64),3000)
        print(name,trace['sdk_frames_matched'],trace['sdk_frames_checked'],trace['paired_read_hz'],
              trace['write_hz'],len(slots),sum((dt>0).sum() for dt,_ in slots)/64)
    args.out.write_text(json.dumps(data,indent=2))
