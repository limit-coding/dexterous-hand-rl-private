import json
from pathlib import Path
p=Path(__file__).resolve().parent
chosen=json.loads((p/'baseline.json').read_text())
for f in ['search_result.json','cycles_result.json']:
    rows=json.loads((p/f).read_text())['rows']
    def key(r):
        return r['passed'], r['window_ok']+r['tail_ok']-r['drops'], r['median_min_2s_deg'], r['median_total']
    for r in sorted(rows,key=key,reverse=True)[:4]:
        if r['design'] not in chosen: chosen.append(r['design'])
for design in chosen:
    if 'frequency' not in design:
        design.update(frequency=0.,coupling=0.,amplitude=[0.]*7,phase_offset=[0.]*7)
(p/'shortlist.json').write_text(json.dumps(chosen,indent=2))
