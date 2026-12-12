"""Compare frozen height-conditioned strokes against matched contemporary controls."""
import argparse
import json
from pathlib import Path

import numpy as np

from material_results import compare


def analyze(path):
    r = json.loads(path.read_text())
    assert r['mode']=='validate' and r['steps']==3000
    rows={a['kind']:a for a in r['ranking']}
    assert set(rows)=={'original','estimated','shuffled','constant'}
    assert not any(rows['original']['delta'])
    np.testing.assert_array_equal(rows['estimated']['delta'],rows['shuffled']['delta'])
    np.testing.assert_array_equal(rows['estimated']['delta'],rows['constant']['delta'])
    for kind,row in rows.items():
        g=np.asarray(row['gate'])
        h=np.asarray(row['estimated_height_mm'])
        assert g.shape==h.shape==(r['n'],)
        if kind=='constant':
            assert np.all(g==g[0])
        else:
            expected=np.clip((-.25-h)/1.5,0.,1.)
            if kind=='shuffled':
                np.testing.assert_array_equal(np.sort(g),np.sort(expected))
            else:
                np.testing.assert_array_equal(g,expected)
    summary={k:{field:int(sum(row[field])) for field in ('passed','drops')} for k,row in rows.items()}
    rng=np.random.default_rng(96123)
    effects={k:{field:compare(np.asarray(rows[k][field]),np.asarray(rows['estimated'][field]),rng)
                for field in ('passed','drops')} for k in ('original','shuffled','constant')}
    out=dict(seed=r['seed'],n=r['n'],counts=summary,estimated_minus_control=effects)
    path.with_name(path.stem+'_effects.json').write_text(json.dumps(out,indent=2))
    print(summary,effects['original'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    analyze(p.parse_args().path)
