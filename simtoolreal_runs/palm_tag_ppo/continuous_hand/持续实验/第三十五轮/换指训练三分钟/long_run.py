"""Evaluate the already frozen six-update handoff models for three full uninterrupted minutes."""
import argparse
import hashlib
from pathlib import Path
import late_training
from handoff import Handoff,handoff_weight
from surface_bus import run

p=argparse.ArgumentParser()
p.add_argument('--seed',type=int,required=True)
p.add_argument('--out',required=True)
p.add_argument('--ordinary',required=True)
p.add_argument('--recovery',required=True)
a=p.parse_args()
a.n,a.steps,a.endurance,a.radius_mm=64,9000,True,.5
a.mode,a.setter,a.variant,a.arm,a.mm='validate','spawn','continued','compare',4
a.domain,a.prefix,a.iteration,a.final_iteration,a.branch='normal','fusion_handoff34',0,6,'compare'
for b in ('ordinary','recovery'):
    path=Path('run')/f'{a.prefix}_{b}_iter06.pt'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==getattr(a,b)
late_training.mix_weight=handoff_weight
assert handoff_weight(94)==handoff_weight(1793)==0
run(a,experiment=Handoff(a))
