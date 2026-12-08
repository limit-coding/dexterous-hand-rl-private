"""Independently validate minute checkpoints of an uninterrupted motor-bus simulation."""
import json

from common import here, np
from endurance_trial import measure, verify


class MinuteChecks:
    def __init__(self,args,names):
        self.args = args
        self.names = names
        self.minutes = []
        self.passed = None

    def record(self,delta,pose,end,drop,invalid,center,layout):
        steps,lanes = delta.shape
        assert steps == 3000*(1+len(self.minutes))
        metric = measure(delta,end,drop,invalid)
        for start in range(0,lanes,32):
            sl = slice(start,start+32)
            angles = verify(pose[:,sl],delta[:,sl],drop[sl],center)
            independent = measure(angles,end[sl],drop[sl],invalid[sl])
            np.testing.assert_array_equal(np.asarray(metric['passed'])[sl],independent['passed'])
        current = np.asarray(metric['passed'])
        self.passed = current if self.passed is None else self.passed & current
        metric['cumulative_passed'] = self.passed.tolist()
        self.minutes.append(metric)
        args = self.args
        report = dict(seed=args.seed,n=args.n,seconds=steps//50,arms=[(name,args.radius_mm) for name in self.names],
                      layout=layout.tolist(),minutes=self.minutes,first_end=end.tolist(),
                      first_drop=drop.tolist(),first_invalid=invalid.tolist())
        dest = here/'run'/f'{args.out}_{steps//50}s.json'
        tmp = dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(report,allow_nan=False))
        tmp.replace(dest)
        print('verified seconds',steps//50,[(s,int(self.passed[i].sum()),int((drop[i]>=0).sum()))
                                          for s,i in zip(self.names,layout)],flush=True)
        return dict(metric,passed=self.passed.tolist())
