"""Build isolated simulator entry points from the exact archived material-test implementation."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
base=root.parent/'fingermat20_src'
edits={
    'gmh15_task.py':('f5ab0c723903ff92dbe36fc1a8ae34627fcef6d0034620b15dc724d4ef8451a3',[
        ('from finger_groups import shape_groups','from anatomy import anatomical_groups as shape_groups'),
        ('assert coefficients.shape == (self.num_envs, 3)','assert coefficients.shape == (self.num_envs, 7)')]),
    'surface_handoff.py':('156a2e385ce3aa7e023ccb09dd6ce7b2f02cb069cbc8f5b1f139fd6caf555439',[
        ('coefficients = np.empty((total, 3))','coefficients = np.empty((total, 7))')])}
for name,(digest,replacements) in edits.items():
    src=(base/name).read_bytes()
    assert hashlib.sha256(src).hexdigest()==digest
    s=src.decode()
    for a,b in replacements:
        assert s.count(a)==1
        s=s.replace(a,b)
    (root/name).write_text(s)
