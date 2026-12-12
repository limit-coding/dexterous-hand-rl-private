import ctypes
from pathlib import Path
import numpy as np
import torch

class SurfaceDistance:
    def __init__(self):
        here = Path(__file__).resolve().parent
        self.lib = ctypes.CDLL(str(here/'libgap.so'))
        self.lib.init_gap.argtypes = [ctypes.c_char_p]
        if self.lib.init_gap(str(here/'scene.xml').encode()):
            raise RuntimeError('Could not load palm clearance geometry')
        array = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
        self.lib.gap_batch.argtypes = [ctypes.c_int, array, array, array]
        self.lib.gap_batch.restype = None

    def measure(self, pose):
        values = np.ascontiguousarray(pose, dtype=np.float64)
        gap = np.empty(len(values))
        gradient = np.empty_like(values)
        self.lib.gap_batch(len(values), values, gap, gradient)
        return gap, gradient

    def __call__(self, pose):
        gap, gradient = self.measure(pose.detach().cpu().numpy())
        # Use the geometry kernel's exact signed value and its local pose derivative.
        return pose.new_tensor(gap) + ((pose-pose.detach()) * pose.new_tensor(gradient)).sum(-1)
