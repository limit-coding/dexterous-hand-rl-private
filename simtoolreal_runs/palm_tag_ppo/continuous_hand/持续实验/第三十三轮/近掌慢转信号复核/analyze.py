"""Compare a fixed reward signal before first observed 3-D stalls with time-matched live controls."""
import json
from pathlib import Path
import numpy as np
from reward_signal import signal

here = Path(__file__).resolve().parent
records = here.parent.parent / '第三十二轮'
names = ['nominal', 'zero', 'both080', 'both120']
events = {name: [] for name in names}


for batch, seed in zip('AB', (483296, 947531)):
    stem = 'fusion_highmu32_' + batch
    quiet = json.loads((records / (stem + '_quiet.json')).read_text())
    raw = json.loads((records / (stem + '.json')).read_text())
    assert quiet['seed'] == raw['seed'] == seed and quiet['names'] == names
    with np.load(here / (stem + '_trace.npz')) as trace, np.load(records / (stem + '_initial.npz')) as ini:
        pose, layout, initial = trace['pose'], trace['layout'], ini['pose']
        np.testing.assert_array_equal(trace['pose_ticks'], np.arange(1, 3001))
        np.testing.assert_array_equal(layout, ini['layout'])
    for arm, name in enumerate(names):
        cases = quiet['trials'][arm]
        trials = [(j, round(t['late_first_start_s'] * 50)) for j, t in enumerate(cases) if t['late_any']]
        if not trials:
            continue
        # The previous half-second and event onset are fixed landmarks; neither uses future motion.
        anchors = np.unique([tick - offset for _, tick in trials for offset in (0, 25)])
        signals = np.array([signal(np.vstack((initial[arm, j], pose[:, lane])), anchors)
                            for j, lane in enumerate(layout[arm])])
        for j, tick in trials:
            controls = [k for k, t in enumerate(cases) if not t['late_any'] and
                        (raw['rows'][arm]['first_drop_tick'][k] < 0 or raw['rows'][arm]['first_drop_tick'][k] > tick + 100)]
            assert len(controls) > 0
            values = {}
            for off in (25, 0):
                i = np.searchsorted(anchors, tick - off)
                values[str(off)] = dict(case_cost=float(signals[j, i]),
                    control_fraction_positive=float(np.mean(signals[controls, i] > 0)))
            events[name].append(dict(seed=seed, trial=j, onset_s=tick / 50, controls=len(controls), points=values))
summary = {}
for name, rows in events.items():
    summary[name] = {}
    for off in ('25', '0'):
        values = [r['points'][off] for r in rows]
        summary[name][off] = dict(events=len(rows), positive=sum(v['case_cost'] > 0 for v in values),
            matched_control_fraction=float(np.mean([v['control_fraction_positive'] for v in values])))
out = dict(method='First late quiet event per trial. Controls from same arm/seed at same tick, surviving next 2 s and no late quiet event. Offsets in 20 ms ticks before onset.', summary=summary, events=events)
(here / '静止前信号.json').write_text(json.dumps(out, indent=2, allow_nan=False))
print(json.dumps(summary, indent=2))
