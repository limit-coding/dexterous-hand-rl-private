"""Check the 12 s gate on all paired starts in the four-friction sweep."""
from pathlib import Path
import json
import subprocess
import time

folder = Path(__file__).resolve().parent
remote_dir = 'simtoolreal-gmh15-3090/palm_tag_ppo/continuous_hand'
keys = ['remaining','eventual_pass','later_drop','later_slow_without_drop','only_turn_or_tail']
rows = {}
for label, seed in [('A',415827), ('B',863519)]:
    stem = 'fusion_padsweep20_' + label
    local = folder/(stem+'_gates.json')
    while not local.exists():
        try:
            command = (f'cd ~/{remote_dir} && source surface19_src/env.sh && test -s run/{stem}.json '
                       f'&& (test -s run/{stem}_gates.json || python fixturelong20_src/gates.py run/{stem}.json)')
            res = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','3090',command],
                                 timeout=120)
            if res.returncode == 0:
                subprocess.run(['rsync','-az','-e','ssh -o BatchMode=yes -o ConnectTimeout=10',
                                f'3090:{remote_dir}/run/{local.name}',str(folder)+'/'],check=True,timeout=80)
        except subprocess.SubprocessError as exc:
            print(exc,flush=True)
        if not local.exists():
            time.sleep(40)
    report = json.loads(local.read_text())
    assert (report['seed'],report['n']) == (seed,96)
    for r in report['rows']:
        gate = next(g for g in r['gates'] if g['time_s'] == 12)
        assert gate['remaining'] == sum(gate[k] for k in keys[1:])
        rows.setdefault(r['condition'],[]).append({key:gate[key] for key in keys})
out = {}
for arm, batches in rows.items():
    assert len(batches) == 2
    out[arm] = {key:sum(g[key] for g in batches) for key in keys}
    out[arm]['starts'] = 192
(folder/'四档摩擦前12秒两批.json').write_text(json.dumps(out,indent=2))
print(out,flush=True)
