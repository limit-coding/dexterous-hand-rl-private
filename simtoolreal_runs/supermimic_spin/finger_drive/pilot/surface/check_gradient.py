import sys
import numpy as np
from scipy.spatial.transform import Rotation
from surface_reward import SurfaceDistance
s=SurfaceDistance()
z=np.load(sys.argv[1])
x=z['pose']
d,grad=s.measure(x)
errors=np.abs(d-z['truth'])
rng=np.random.default_rng(983)
direction=rng.normal(size=(len(x),6))
direction[:,3:]*=20
def perturb(h):
    q=x.copy()
    q[:,:3]+=direction[:,:3]*h
    r=Rotation.from_matrix(x[:,3:].reshape(-1,3,3))
    q[:,3:]=(Rotation.from_rotvec(h*direction[:,3:])*r).as_matrix().reshape(-1,9)
    return q
a,b=perturb(1.e-6),perturb(-1.e-6)
reference=(s.measure(a)[0]-s.measure(b)[0])/2.e-6
actual=(grad*(a-b)/2.e-6).sum(1)
print('distance max mm',1000*errors.max(),'gradient abs error p50/p95',np.percentile(np.abs(reference-actual),[50,95]))
assert errors.max()<1.e-5 and np.percentile(np.abs(reference-actual),95)<.03
