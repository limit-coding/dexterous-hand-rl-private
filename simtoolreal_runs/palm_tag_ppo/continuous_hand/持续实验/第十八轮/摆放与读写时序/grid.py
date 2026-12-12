"""Cross physical release jitter and SDK recording offsets, duplicating every cell."""
import argparse
import json
from common import here,np
from spawn_fixture import FreeStart
from grid_bus import run


class Grid(FreeStart):
    def __init__(self,args):
        super().__init__(args)
        chosen=self.placements[self.indices[1]]['shift_mm']
        assert chosen==[-.6,6.6,5.1]
        self.indices=[1,1]
        self.arms=[(3,'scan')]*2
        self.names=['replica_a','replica_b']
        self.video_name=self.names[0]
        args.fixture_xyz_mm=[chosen,chosen]
        rng=np.random.default_rng(np.random.SeedSequence([args.seed,802791]))
        self.offsets=rng.uniform(-args.radius_mm,args.radius_mm,(args.positions,3))*.001
        self.phases=(np.arange(args.clocks)+rng.random(args.clocks))/args.clocks
        args.grid_phase=np.tile(self.phases,args.positions)
        args.grid_offset=np.repeat(self.offsets,args.clocks,axis=0)
        args.n=len(args.grid_phase)

    def bus_schedule(self,phase,steps):
        np.testing.assert_array_equal(phase,self.args.grid_phase)
        reads,events=super().bus_schedule(phase,steps)
        for arr in [self.reads]+[v for pair in self.events for v in pair]:
            cells=arr.reshape(steps,self.args.positions,self.args.clocks)
            np.testing.assert_array_equal(cells,np.broadcast_to(cells[:,:1],cells.shape))
        first_due=np.logical_or.reduce([dt>0 for dt,_ in self.events])
        self.first_write_tick=(31+first_due[31:].argmax(0)).reshape(self.args.positions,self.args.clocks)[0].tolist()
        assert np.all(first_due[31:].any(0))
        return reads,events

    def summarize(self,result):
        super().summarize(result)
        result.update(position_offsets_mm=(self.offsets*1000).tolist(),recording_offsets=self.phases.tolist(),
                      first_possible_stroke_write_tick=self.first_write_tick)
        with np.load(here/'run'/(self.args.out+'_initial.npz')) as s:
            np.testing.assert_array_equal(s['pose'][0],s['pose'][1])
            np.testing.assert_array_equal(s['jitter_m'],self.args.grid_offset)
        with np.load(here/'run'/(self.args.out+'_probe.npz')) as s:
            np.testing.assert_allclose(s['bodies'][:,:,:,:3],s['states'][1::2,:,:,:3],atol=2e-6)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--positions',type=int,required=True)
    p.add_argument('--clocks',type=int,required=True)
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    a.radius_mm=.5
    a.mode='validate'
    a.setter='spawn'
    run(a,experiment=Grid(a))
