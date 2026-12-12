"""Rank on joint pass rate, then failure modes; hold back fresh seeds for validation."""
import json
import sys
from pathlib import Path
rows=[]
for name in sys.argv[1:]:
    data=json.loads(Path(name).read_text())
    rows.extend(data['rows'])
def score(r):
    n=r['tested']
    return (r['passed']/n,(r['window_ok']+r['tail_ok']-r['drops'])/n,r['median_min_2s_deg'],r['median_total'])
for r in sorted(rows,key=score,reverse=True)[:9]:
    print(r['passed'],r['tested'],r['drops'],round(r['median_total'],2),round(r['median_min_2s_deg'],2),round(r['median_tail'],2),r['design'])
