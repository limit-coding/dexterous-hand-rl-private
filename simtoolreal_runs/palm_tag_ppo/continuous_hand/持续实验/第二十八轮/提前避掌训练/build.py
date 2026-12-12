from pathlib import Path
import hashlib
src=Path(__file__).resolve().parent
old=(src.parent/'guardlong24_src/late_training.py').read_text()
assert hashlib.sha256(old.encode()).hexdigest()=='39fef81033a2ed9b15bb6eab0e430bf782f0b0fcd128c124f841693825f31c1a'
key="SOURCE.parent/'slow21_src/fusion_spawnppo18_iter12.pt'"
assert old.count(key)==1
(src/'late_training.py').write_text(old.replace(key,"here/'run/fusion_spawnppo18_iter12.pt'"))
guard=(src/'guard_original.py').read_text()
for key,repl in [('((.004-gap)/.004)','((self.margin-gap)/self.margin)'),('guard_distance_m=.004','guard_distance_m=self.margin')]:
    assert guard.count(key)==1
    guard=guard.replace(key,repl)
(src/'width_guard.py').write_text(guard)
