import numpy as np

DIMS={'encoder':list(range(14))+list(range(19,26))+list(range(34,37)),
      'touch':list(range(14,19))+list(range(26,31))}

def predictors(x,ticks,ti,li):
    # Actor x at tick t was acquired before integration from t to t+1.
    phase=np.arctan2(x[ti,li,31],x[ti,li,32])
    secs=ticks[ti]*.02
    clock=np.column_stack([secs,secs**2,np.maximum(0.,secs-6.),np.maximum(0.,secs-8.),
                           np.sin(phase),np.cos(phase),np.sin(2*phase),np.cos(2*phase)])
    def sensor(columns):
        past=x[:,:,columns]
        return np.column_stack([past[ti,li],(past[ti-1,li]+past[ti-2,li]+past[ti-3,li])/3])
    enc=np.column_stack([clock,sensor(DIMS['encoder'])])
    return dict(clock=clock,encoder=enc,fused=np.column_stack([enc,sensor(DIMS['touch'])]))

