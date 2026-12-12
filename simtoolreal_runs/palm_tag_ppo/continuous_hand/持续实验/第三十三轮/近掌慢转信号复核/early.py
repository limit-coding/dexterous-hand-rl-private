"""Audit the last available reward tick 0.5 s ahead of early continuity failures."""
from pathlib import Path
import json
import numpy as np
from reward_signal import signal

here = Path(__file__).resolve().parent
records = here.parent.parent / '第三十二轮'
names = ['nominal', 'zero', 'both080', 'both120']
events = {name: [] for name in names}
for batch, seed in zip('AB', (483296, 947531)):
    stem = 'fusion_highmu32_' + batch
    gates = json.loads((records / (stem + '_gates.json')).read_text())
    assert gates['seed'] == seed
    with np.load(here / (stem + '_trace.npz')) as trace, np.load(records / (stem + '_initial.npz')) as ini:
        pose, layout, initial = trace['pose'], trace['layout'], ini['pose']
        np.testing.assert_array_equal(trace['pose_ticks'], np.arange(1, 3001))
        np.testing.assert_array_equal(layout, ini['layout'])
    for arm, (name, row) in enumerate(zip(names, gates['rows'])):
        assert row['condition'] == name
        slow = np.array(row['first_slow_end_tick'])
        drop = np.array(row['first_drop_tick'])
        # Decision every five ticks, first eligible reward at tick 215.
        anchors = ((slow - 25) // 5) * 5
        cases = np.flatnonzero((anchors >= 215) & (slow <= 500) & (drop > slow))
        ticks = np.unique(anchors[cases])
        if not len(ticks):
            continue
        values = np.array([signal(np.vstack((initial[arm, j], pose[:, lane])), ticks)
                           for j, lane in enumerate(layout[arm])])
        for j in cases:
            tick = anchors[j]
            i = np.searchsorted(ticks, tick)
            controls = (slow > slow[j]) & (drop > slow[j])
            assert controls.any()
            events[name].append(dict(seed=seed, trial=int(j), first_slow_s=slow[j]/50,
                evaluated_s=tick/50, cost=float(values[j, i]), matched_controls=int(controls.sum()),
                control_fraction_positive=float(np.mean(values[controls, i] > 0))))
summary = {arm: dict(events=len(rows), positive=sum(r['cost'] > 0 for r in rows),
                      matched_control_fraction=float(np.mean([r['control_fraction_positive'] for r in rows])))
           for arm, rows in events.items()}
out = dict(method='Retrospective. First slow failure before/at 10 s, alive at event; latest reward tick at least 0.5 s before failure and after 4.2 s. Equal weight per event. Same-time same-seed controls still compliant at event.', summary=summary, events=events)
(here / '早期首次慢转前信号.json').write_text(json.dumps(out, indent=2, allow_nan=False))
print(summary)
