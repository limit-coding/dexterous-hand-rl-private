"""Repair the mislabeled design hash from the two pre-validation runs after checking their saved starts."""
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np

root=Path.cwd()
design_path=root/'fixture17_src/无穿入起点.json'
settings=json.loads(design_path.read_text())['rows']
design_hash=hashlib.sha256(design_path.read_bytes()).hexdigest()
ck_hash=hashlib.sha256((root/'run/fusion_residualppo13_iter20.pt').read_bytes()).hexdigest()
for label,seed in [('smoke',528763),('select',687419)]:
    path=root/f'run/fusion_freestart17_{label}.json'
    d=json.loads(path.read_text())
    assert d['seed']==seed and d['mode']==label
    assert d['checkpoint_sha256']==ck_hash
    if d['fixture_sha256']==design_hash:
        continue
    assert d['fixture_sha256']==ck_hash and [r['shift_mm'] for r in d['rows']]==[s['shift_mm'] for s in settings]
    with np.load(path.with_name(path.stem+'_initial.npz')) as z:
        np.testing.assert_array_equal(z['offset_xyz_mm'],[s['shift_mm'] for s in settings])
    backup=path.with_suffix('.before_digest_fix')
    if not backup.exists():
        shutil.copy2(path,backup)
    d['fixture_sha256']=design_hash
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,allow_nan=False))
    tmp.replace(path)
    print(label,design_hash,ck_hash,flush=True)
