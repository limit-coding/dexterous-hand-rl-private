"""Uninterrupted three-minute, four-surface replication of the fixed-axis test."""
import argparse
from pathlib import Path
from importlib.util import module_from_spec,spec_from_file_location
from surface_bus import run
spec=spec_from_file_location('friction32_long_trial',Path(__file__).resolve().parent.parent/'friction31_src/trial.py')
module=module_from_spec(spec)
spec.loader.exec_module(module)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.n,a.steps,a.endurance,a.radius_mm=64,9000,True,.5
    a.mode,a.setter='validate','spawn'
    run(a,experiment=module.SplitTrial(a))
