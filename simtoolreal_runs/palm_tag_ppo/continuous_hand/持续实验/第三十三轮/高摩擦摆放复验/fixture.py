import argparse
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
from surface_bus import run

base=Path(__file__).resolve().parent.parent/'highmu32_src/trial.py'
spec=spec_from_file_location('verified_palm_materials',base)
mod=module_from_spec(spec)
spec.loader.exec_module(mod)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--radius-mm',type=float,choices=[.5,1.],required=True)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.n,a.steps,a.mode,a.setter=128,3000,'validate','spawn'
    run(a,experiment=mod.MaterialTest(a))
