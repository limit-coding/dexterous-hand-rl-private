"""Transfer frozen standard and clearance-trained handoffs to the high-thumb condition."""
import argparse
import json
from common import np
from pathlib import Path
import importlib.util
base = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location('uneven_finger_material', base/'uneven27_src/experiment.py')
uneven = importlib.util.module_from_spec(spec)
spec.loader.exec_module(uneven)
Uneven = uneven.Uneven
from long import Frozen, SOURCE, NAMES
from sequential_pad_loop import PadLoop
from surface_bus import run

class GuardMaterial(Frozen):
    configure = Uneven.configure

    def __init__(self, args):
        PadLoop.__init__(self,args)
        self.manifest = json.loads((SOURCE/args.manifest).read_text())
        assert self.manifest['smoke']==(args.steps!=3000)
        self.files = self.manifest['models']
        assert len(set(m['sha256'] for m in self.files))==3
        self.names,self.video_name = NAMES,NAMES[-1]
        self.settings = [(1,.25,1.5)]*3
        self.arms = [(i,'scan') for i in range(3)]
        self.shift = [-.6,6.6,5.1]
        args.fixture_xyz_mm = [self.shift]*3
        args.coefficients = [(.1,.65,.5,.5,.35,.5,.8)]*3

    def summarize(self, result):
        super().summarize(result)
        for ids, row, coeff in zip(self.layout,result['rows'],self.args.coefficients):
            ticks = self.first_drop[ids].cpu().numpy()
            np.testing.assert_array_equal(ticks>0,row['drops'])
            row.update(first_drop_tick=ticks.tolist(),finger_mu=list(coeff[1:6]),palm_mu=.1,shell_mu=.8,cube_mu=.8)
        result.update(readback_envs=self.readback,separated_shapes=self.shape_counts)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('seed','n','steps'):
        p.add_argument('--'+k,type=int,required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--manifest',required=True)
    args=p.parse_args()
    args.radius_mm,args.setter=.5,'spawn'
    run(args,experiment=GuardMaterial(args))
