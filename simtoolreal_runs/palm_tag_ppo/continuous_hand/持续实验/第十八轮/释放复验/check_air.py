"""Check each matched release against gravity and the independently refreshed rigid body."""
import json
import sys
from pathlib import Path
import numpy as np

path=Path(sys.argv[1])
with np.load(path) as z:
    x=z['states']
    b=z['bodies']
    initial=z['initial']
    shifts=z['shifts']
    assert x.shape[0]==6 and x.shape[1]==5
    np.testing.assert_allclose(shifts[2:],[[0,0,93],[30,0,93],[-30,0,93]])
    np.testing.assert_allclose(b[:,:,:,:3],x[1::2,:,:,:3],atol=2e-6,rtol=0)
    np.testing.assert_allclose(x[0,:,:,:7],initial,rtol=0,atol=1e-7)
    motion=x[1::2,2:,:,:3]-x[::2,2:,:,:3]
    velocity=x[1::2,2:,:,7:10]
    np.testing.assert_allclose(motion[:,:,:,:2],0,atol=4e-6)
    np.testing.assert_allclose(velocity[:,:,:,:2],0,atol=3e-4)
    for i in range(3):
        np.testing.assert_allclose(velocity[i,:,:,2],-9.81*.02*(i+1),atol=.001)
        np.testing.assert_allclose(motion[i,:,:,2],-.00206-.003924*i,atol=.00010)
    result=dict(seed=int(z['seed']),air_starts=int(np.prod(x.shape[1:3])*3/5),
                median_dz_mm=(1000*np.median(motion[:,:,:,2],axis=(1,2))).tolist(),
                median_vz=np.median(velocity[:,:,:,2],axis=(1,2)).tolist(),
                max_body_difference_mm=float(abs(b[:,:,:,:3]-x[1::2,:,:,:3]).max()*1000),
                median_max_joint_change_first_tick_deg=np.median(np.rad2deg(abs(z['joints'][0]-z['initial_joints'])).max(-1),axis=1).tolist())
path.with_name(path.stem+'_verified.json').write_text(json.dumps(result,indent=2))
print(result)
