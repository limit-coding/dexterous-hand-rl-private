"""Paired 320x240, blur and reduced-contrast test on the same physical trajectories and tag sizes."""
import cv2
import numpy as np
from size_trial import prepare,compare
from render import render,here,PalmCamera
from evaluate import pool

def degraded(base):
    class DegradedCamera(base):
        def rgb(self,joints,xyz,xyzw):
            original=super().rgb(joints,xyz,xyzw)
            image=cv2.resize(original,(320,240),interpolation=cv2.INTER_AREA)
            image=cv2.GaussianBlur(image,(7,7),1.,borderType=cv2.BORDER_REFLECT_101)
            image=np.rint(.70*image.astype(np.float32)+25).clip(0,255).astype(np.uint8)
            # Return to the calibrated pixel coordinates; this interpolation adds no new detail.
            return cv2.resize(image,(640,480),interpolation=cv2.INTER_LINEAR)
    return DegradedCamera

if __name__=='__main__':
    cls,layout=prepare()
    for size,base,meta,factor in [(36,PalmCamera,None,1.),(24,cls,layout,2/3)]:
        path=here/f'低清成像_{size}mm'
        path.mkdir(exist_ok=True)
        for lab in 'AB':
            if not (path/(lab+'_标签测量.npz')).exists():render(lab,path,degraded(base),meta,factor)
        pool(path)

    compare(here/'低清成像_36mm',here/'低清成像_24mm')
